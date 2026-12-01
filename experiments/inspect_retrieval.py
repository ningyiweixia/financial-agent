from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from config import Settings
from main import create_app

questions = {
    "知识库内问题": [
        "存款保险最高偿付限额是多少？",
        "银行倒闭了，我的钱最多能赔多少？",
        "个人不良征信信息保存多久？",
        "存款保险条例的适用范围是什么？",
    ],
    "知识库外金融问题": [
        "目前住房贷款利率是多少？",
        "银行卡丢失后如何挂失？",
        "购买股票需要缴纳多少手续费？",
        "如何提高个人贷款审批通过率？",
    ],
    "完全无关问题": [
        "Python装饰器是什么？",
        "红烧肉怎么做？",
        "电磁波的传播速度是多少？",
    ],
}

def main() -> None:
    with TemporaryDirectory() as directory:
        app = create_app(Settings(db_path=str(Path(directory) / "demo.db")))
        with TestClient(app):
            retriever = app.state.retriever

            for category, items in questions.items():
                print(f"\n========== {category} ==========")

                for question in items:
                    print(f"\n问题：{question}")

                    documents = retriever.search(
                        question,
                        top_k=3
                    )

                    for document in documents:
                        print(
                            f"相似度：{document['score']:.4f}",
                            f"标题：{document['title']}"
                        )
                        print(document["content"])


if __name__ == "__main__":
    main()
