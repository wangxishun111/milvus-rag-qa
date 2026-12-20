# 图片向量与图文检索

图片能力使用独立的 Milvus collection（默认 `rag_images`），不会改动现有文本 collection。Chinese-CLIP 将中文查询和图片编码到共同的 512 维向量空间；BLIP 根据图片生成英文描述，程序再从描述抽取关键词作为标签。图片记录保留来源路径、文件名、内容哈希、向量、描述和标签。描述/标签会存进 Milvus，不会写回原图片。

## 准备和索引

```powershell
pip install -e ".[image]"
```

若要使用 Web 界面，一并安装 UI 依赖：

```powershell
pip install -e ".[ui,image]"
```

把 JPG、JPEG、PNG、WEBP 或 BMP 文件放到 `data/images/`（或设置 `IMAGE_DIR`），然后运行：

```powershell
python scripts/image_search.py index
```

首次运行会从 Hugging Face 下载 Chinese-CLIP 和 BLIP 模型。HF 未认证提示和 Windows symlink 提示不会阻止运行，但未认证可能遇到较低下载速率。模型默认缓存于 `%USERPROFILE%\.cache\huggingface\hub`。

索引会按相对路径识别图片，并通过内容哈希跳过未变更文件。更新编码模型、描述模型或希望刷新旧标签时，运行 `python scripts/image_search.py index --refresh-tags`；该选项会重新生成描述/标签和图片向量。模型初始化信息会在每次新进程中出现，命令行每次单独启动也会产生模型加载延迟。

## 搜索

```powershell
python scripts/image_search.py search "穿红色衣服的人在室内" --strategy rerank --top-k 12
```

也可以启动 Streamlit，在“图文图片检索”输入描述：

```powershell
streamlit run app/streamlit_app.py
```

浏览器访问 Streamlit 输出的地址（默认 `http://localhost:8501`）。启动前需保证 Docker Desktop/Milvus 可用，并且已经完成图片索引。

三种策略分别是：

* `dense`：只按 Chinese-CLIP 余弦相似度检索。
* `filtered`：用查询属性映射出的英文关键词匹配描述、标签、文件名和相对路径，再按 CLIP 相似度排序。
* `rerank`：在过滤候选中先按关键词命中数，再按 CLIP 相似度排序。

分数是 Chinese-CLIP 余弦相似度，用于同一模型和数据集内排序，不是概率或置信度。过滤依赖英文描述、自动标签及文件名；如“白色汽车”可能因白色仅出现在背景文字中而误匹配，也可能因标签未提到颜色而漏检。建议用 `dense` 作为召回对照，并抽样核验标签。

搜索输出中的 `lexical_matches` 是标签/描述/文件名/路径匹配到的关键词数；它不是模型置信度。图片排序使用 `score`（向量相似度）和该关键词命中数。

## 人工抽样检查标签

```powershell
python scripts/image_search.py review --sample-size 100 --seed 7 --output reports/image_tag_review.csv
```

CSV 包含生成描述、生成标签以及 `human_correct`、`human_tags`、`reviewer_notes` 列。人工检查时应按图片核对关键对象、属性、场景、颜色和人物/物体关系。`human_correct` 使用 `true`/`false`，然后按正确率及错误类型汇总样本；固定 seed 可复现抽样。

## 检索评测

为每个查询维护人工相关图片 ID 清单，文件格式如下（ID 是相对于 `IMAGE_DIR` 的路径）：

```json
[
  {"query": "穿红色衣服的人在室内", "relevant_images": ["people/a.jpg", "events/b.png"]}
]
```

保存为 `scripts/image_eval_set.json` 后运行：

```powershell
python scripts/evaluate_images.py --top-k 10 --repeats 3
```

报告 image count、Recall@K、mAP@K、nDCG@K、平均查询延迟和 P95 延迟，并比较纯向量、关键词/标签过滤、过滤后重排。建议覆盖颜色、场景、动作、组合属性、无结果查询和不同难度；扩大图片库后重复跑同一查询集，分别记录数据规模与延迟。评测集必须由人工标注，不要从模型生成标签直接构造 ground truth。
