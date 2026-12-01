from sqlite_loan_store import SQLiteLoanStore
from rag.embedding_retriever import FinancialRetriever

"""
Python 类型	JSON Schema
str	        "type": "string"
int	        "type": "integer"
bool	    "type": "boolean"
list	    "type": "array"
dict	    "type": "object"
"""

MATERIAL_RULES = {
    "借记卡开户": ["身份证", "手机号"],
    "个人贷款申请": [
        "身份证",
        "收入证明",
        "征信授权书"
    ]
}

# additionalProperties: False，不允许出现未定义的额外参数
# properties 参数
# required 必填参数
CHECK_MATERIALS_TOOL = {
    "type": "function",
    "name": "check_materials",
    "description": "检查模拟银行业务办理材料是否齐全",
    "parameters": {
        "type": "object",
        "properties": {
            "business_type": {
                "type": "string",
                "enum": list(MATERIAL_RULES),
                "description": "需要办理的银行业务类型"
            },
            "provided_materials": {
                "type": "array",
                "items": {
                    "type": "string",
                }
            }
        },
        "required": [
            "business_type","provided_materials"
        ],
        "additionalProperties": False
    }
}

# 检查材料
def check_materials(
    business_type: str,
    provided_materials: list[str]
) -> dict:

    if business_type not in MATERIAL_RULES:
        raise ValueError('不支持的业务类型')

    need_materials = []
    materials = MATERIAL_RULES[business_type]
    for material in materials:
        if material not in provided_materials:
            need_materials.append(material)

    is_complete = not need_materials

    return {
        "business_type": business_type,
        "is_complete": is_complete,
        "missing_materials": need_materials
    }

QUERY_LOAN_STATUS_TOOL = {
    "type": "function",
    "name": "query_loan_status",
    "description": "根据贷款申请编号查询模拟贷款审批进度",
    "parameters": {
        "type": "object",
        "properties": {
            "application_id": {
                "type": "string",
                "description": "贷款编号",
            },
        },
        "required": ["application_id"],
        "additionalProperties": False,
    },
}

def query_loan_status(
    application_id: str,
    store: SQLiteLoanStore
) -> dict:
    result=store.get_application(application_id)
    if result is None:
        return {
            "found": False,
            "application_id": application_id,
            "message": "未查询到该贷款申请"
        }
    return {
        "found": True,
        **result
    }

SEARCH_FINANCIAL_KNOWLEDGE_TOOL = {
    "type": "function",
    "name": "search_financial_knowledge",
    "description":"检索金融公开法规知识库",
    "parameters": {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
            }
        },
        "required": ["question"],
        "additionalProperties": False,
    },
}

def search_financial_knowledge(
    question: str,
    retriever:FinancialRetriever
) -> dict:
    top_k_documents=retriever.search(question)
    if not top_k_documents:
        return {
            "found": False,
            "documents": [],
            "message": "未检索到相关参考资料"
        }
    return {
        "found": True,
        "documents": top_k_documents
    }

if __name__ == "__main__":
    from tempfile import TemporaryDirectory
    from pathlib import Path

    with TemporaryDirectory() as tmp_dir:
        store = SQLiteLoanStore(
            str(Path(tmp_dir) / "test.db")
        )

        store.init_db()
        store.seed_demo_data()

        result = query_loan_status("LN1001", store)

        assert result["found"] is True
        assert result["status"] == "审核中"
        assert result["application_id"] == "LN1001"

        result = query_loan_status("LN9999", store)

        assert result["found"] is False
        assert result["application_id"] == "LN9999"

        print("贷款查询工具测试通过")
