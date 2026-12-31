"""法条数据加载与解析"""
import json
import os
import glob


class LawChunk:
    """法条切片数据结构"""

    def __init__(self, chunk_id, law_name, article_number, article_title, chapter, section,
                 paragraph_number="", content="", full_reference="", metadata=None):
        self.chunk_id = chunk_id
        self.law_name = law_name
        self.article_number = article_number
        self.article_title = article_title
        self.chapter = chapter
        self.section = section
        self.paragraph_number = paragraph_number
        self.content = content
        if full_reference:
            self.full_reference = full_reference
        else:
            parts = [law_name, article_number]
            if paragraph_number:
                parts.append(paragraph_number)
            self.full_reference = " · ".join(parts)
        self.metadata = metadata if metadata is not None else {}


# 法条数据加载器
class LawDataLoader:
    # data_path: 单个法律 JSON 文件路径; 若传入的是目录, 则加载该目录下所有 *.json
    def __init__(self, data_path):
        self.data_path = data_path

    def load(self):
        """加载 JSON 法条数据, 返回条/款级切片列表.
        支持两种输入:
          - 单个 JSON 文件 (含 law_name + articles)
          - 一个目录 (目录内每个 *.json 视为一部法律, 自动合并)
        """
        if os.path.isdir(self.data_path):
            files = sorted(glob.glob(os.path.join(self.data_path, "*.json")))
        else:
            files = [self.data_path]

        if not files:
            raise FileNotFoundError(f"未找到任何法律数据文件: {self.data_path}")

        chunks = []
        for fp in files:
            with open(fp, "r", encoding="utf-8") as f:
                data = json.load(f)
            chunks.extend(self.parse_one(data, fp))
        return chunks

    # 解析单个法律 JSON 为条/款级切片
    def parse_one(self, data, source):
        law_name = data["law_name"]
        chunks = []

        for article in data["articles"]:
            article_num = article["article_number"]
            article_title = article.get("title", "")
            chapter = article.get("chapter", "")
            section = article.get("section", "")
            content = article["content"]
            paragraphs = article.get("paragraphs", [])

            # 1. 创建条级切片 (完整条文)
            chunk_id = f"{law_name}_{article_num}"
            chunks.append(LawChunk(
                chunk_id=chunk_id,
                law_name=law_name,
                article_number=article_num,
                article_title=article_title,
                chapter=chapter,
                section=section,
                content=content,
                metadata={"level": "article", "has_paragraphs": len(paragraphs) > 0, "source": os.path.basename(source)}
            ))

            # 2. 创建款级切片 (如果有分款)
            for para in paragraphs:
                para_num = para["paragraph_number"]
                para_content = para["content"]
                chunk_id = f"{law_name}_{article_num}_{para_num}"
                chunks.append(LawChunk(
                    chunk_id=chunk_id,
                    law_name=law_name,
                    article_number=article_num,
                    article_title=article_title,
                    chapter=chapter,
                    section=section,
                    paragraph_number=para_num,
                    content=para_content,
                    metadata={"level": "paragraph", "parent_article": article_num, "source": os.path.basename(source)}
                ))

        return chunks
