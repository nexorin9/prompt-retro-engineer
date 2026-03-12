#!/usr/bin/env python3
"""
Web Demo 服务器
使用 FastAPI 构建简单的 Web 界面，支持在线分析
"""

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pathlib import Path
import sys

# 添加 src 目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from classifier import TaskTypeClassifier


# 初始化 FastAPI
app = FastAPI(
    title="Prompt Retro Engineer API",
    description="从 LLM 输出反推原始 prompt 的结构特征"
)

# 加载分类器
classifier = None


def load_model():
    """加载模型"""
    global classifier
    if classifier is None:
        model_path = Path(__file__).parent.parent / "data" / "model_lr.pkl"
        if not model_path.exists():
            raise RuntimeError(f"Model not found at {model_path}")

        classifier = TaskTypeClassifier()
        classifier.load(str(model_path))
    return classifier


class AnalyzeRequest(BaseModel):
    text: str
    verbose: bool = False


class AnalyzeResponse(BaseModel):
    text: str
    task_type: str
    probabilities: dict
    features: dict


class BatchRequest(BaseModel):
    texts: list[str]


class BatchResponse(BaseModel):
    results: list[dict]
    count: int


@app.get("/")
async def root():
    """返回 API 信息"""
    return {
        "name": "Prompt Retro Engineer API",
        "version": "0.1.0",
        "description": "从 LLM 输出反推原始 prompt 的结构特征",
        "endpoints": [
            "/analyze - 单文本分析",
            "/batch - 批量分析",
            "/health - 健康检查",
        ]
    }


@app.get("/health")
async def health():
    """健康检查"""
    try:
        load_model()
        return {"status": "healthy", "model_loaded": True}
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(req: AnalyzeRequest):
    """单文本分析"""
    try:
        clf = load_model()
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    # 预测
    predictions = clf.predict([req.text])
    probabilities = clf.predict_proba([req.text])[0]

    # 提取特征
    features = clf.feature_extractor.extract_all(req.text)

    return AnalyzeResponse(
        text=req.text[:100] + "..." if len(req.text) > 100 else req.text,
        task_type=predictions[0],
        probabilities=dict(zip(clf.label_encoder.classes_, probabilities)),
        features={k: float(v) for k, v in features.items()}
    )


@app.post("/batch", response_model=BatchResponse)
async def batch_analyze(req: BatchRequest):
    """批量分析"""
    try:
        clf = load_model()
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    if not req.texts:
        raise HTTPException(status_code=400, detail="texts list is empty")

    # 限制批量大小
    texts = req.texts[:100]

    # 批量预测
    predictions = clf.predict(texts)
    probabilities = clf.predict_proba(texts)

    results = []
    for i, (text, pred) in enumerate(zip(texts, predictions)):
        prob = dict(zip(clf.label_encoder.classes_, probabilities[i]))
        results.append({
            "index": i,
            "text": text[:100] + "..." if len(text) > 100 else text,
            "task_type": pred,
            "probabilities": prob,
        })

    return BatchResponse(results=results, count=len(results))


# HTML 前端页面
UI_HTML = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Prompt Retro Engineer</title>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; line-height: 1.6; color: #333; max-width: 900px; margin: 0 auto; padding: 20px; background: #f5f5f5; }
        .container { background: white; border-radius: 8px; padding: 30px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); margin-bottom: 20px; }
        h1 { color: #2c3e50; margin-bottom: 10px; }
        .subtitle { color: #7f8c8d; margin-bottom: 20px; }
        .form-group { margin-bottom: 15px; }
        label { display: block; margin-bottom: 5px; font-weight: 600; color: #34495e; }
        textarea { width: 100%; height: 150px; padding: 12px; border: 2px solid #ecf0f1; border-radius: 6px; font-size: 14px; resize: vertical; }
        textarea:focus { outline: none; border-color: #3498db; }
        button { background: #3498db; color: white; padding: 12px 30px; border: none; border-radius: 6px; font-size: 16px; cursor: pointer; transition: background 0.3s; }
        button:hover { background: #2980b9; }
        button:disabled { background: #95a5a6; cursor: not-allowed; }
        .result { margin-top: 20px; padding: 20px; background: #f8f9fa; border-radius: 6px; border-left: 4px solid #3498db; }
        .result h3 { color: #2c3e50; margin-bottom: 15px; }
        .result-item { margin-bottom: 10px; padding: 10px; background: white; border-radius: 4px; }
        .task-type { font-weight: bold; color: #27ae60; }
        .probability { font-size: 13px; color: #7f8c8d; }
        .alert { padding: 15px; background: #f8d7da; border: 1px solid #f5c6cb; color: #721c24; border-radius: 6px; margin-bottom: 20px; }
        .health { padding: 10px 20px; border-radius: 6px; display: inline-block; }
        .health.ok { background: #d4edda; color: #155724; }
        .health.error { background: #f8d7da; color: #721c24; }
        .loading { display: none; margin-top: 15px; color: #3498db; }
        .loading.show { display: block; }
        .char-count { text-align: right; font-size: 12px; color: #7f8c8d; margin-top: 5px; }
    </style>
</head>
<body>
    <div class="container">
        <h1>Prompt Retro Engineer</h1>
        <p class="subtitle">从 LLM 输出反推原始 prompt 的结构特征</p>
        <div id="health" class="health ok">服务运行中</div>
    </div>

    <div class="container">
        <h2>分析文本</h2>
        <div class="form-group">
            <label for="text">输入文本:</label>
            <textarea id="text" placeholder="请输入 LLM 的输出文本..."></textarea>
            <div class="char-count"><span id="charCount">0</span> 字符</div>
        </div>
        <button id="analyzeBtn">分析</button>
        <div id="loading" class="loading">分析中，请稍候...</div>

        <div id="result" class="result" style="display: none;">
            <h3>分析结果</h3>
            <div class="result-item">
                <strong>检测的指令类型：</strong>
                <span id="taskType" class="task-type"></span>
            </div>
            <div class="result-item">
                <strong>文本预览：</strong>
                <span id="textPreview"></span>
            </div>
            <div class="result-item">
                <strong>类型概率分布：</strong>
                <ul id="probabilities"></ul>
            </div>
        </div>
    </div>

    <script>
        async function checkHealth() {
            try {
                const res = await fetch('/health');
                const data = await res.json();
                const el = document.getElementById('health');
                if (data.status === 'healthy') {
                    el.textContent = '服务运行中 - 模型已加载';
                    el.className = 'health ok';
                } else {
                    el.textContent = '警告: ' + data.error;
                    el.className = 'health error';
                }
            } catch (e) {
                document.getElementById('health').textContent = '错误: 无法连接到服务器';
            }
        }

        async function analyze() {
            const text = document.getElementById('text').value.trim();
            const btn = document.getElementById('analyzeBtn');
            const loading = document.getElementById('loading');
            const result = document.getElementById('result');

            if (!text) {
                alert('请输入文本');
                return;
            }

            btn.disabled = true;
            loading.classList.add('show');
            result.style.display = 'none';

            try {
                const res = await fetch('/analyze', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ text: text })
                });

                const data = await res.json();

                if (res.ok) {
                    document.getElementById('textPreview').textContent = data.text;
                    document.getElementById('taskType').textContent = data.task_type;
                    document.getElementById('taskType').style.color = '#27ae60';

                    const ul = document.getElementById('probabilities');
                    ul.innerHTML = '';
                    for (const [type, prob] of Object.entries(data.probabilities)) {
                        const li = document.createElement('li');
                        li.textContent = type + ': ' + (prob * 100).toFixed(2) + '%';
                        ul.appendChild(li);
                    }

                    result.style.display = 'block';
                } else {
                    alert('分析失败: ' + data.detail);
                }
            } catch (e) {
                alert('请求失败: ' + e.message);
            } finally {
                btn.disabled = false;
                loading.classList.remove('show');
            }
        }

        document.getElementById('text').addEventListener('input', () => {
            document.getElementById('charCount').textContent = document.getElementById('text').value.length;
        });

        document.getElementById('analyzeBtn').addEventListener('click', analyze);

        // 初始化
        checkHealth();
    </script>
</body>
</html>
"""


@app.get("/ui", response_class=HTMLResponse)
async def ui():
    """返回前端页面"""
    return UI_HTML


@app.get("/api-docs", response_class=HTMLResponse)
async def api_docs():
    """返回 Swagger UI"""
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Prompt Retro Engineer API</title>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5/swagger-ui.css">
    </head>
    <body>
        <div id="swagger-ui"></div>
        <script src="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5/swagger-ui-bundle.js"></script>
        <script>
            window.onload = () => {
                window.ui = SwaggerUIBundle({
                    url: '/openapi.json',
                    dom_id: '#swagger-ui',
                });
            };
        </script>
    </body>
    </html>
    """


def main():
    """启动服务器"""
    import argparse

    parser = argparse.ArgumentParser(description="启动 Prompt Retro Engineer 服务器")
    parser.add_argument("--host", default="127.0.0.1", help="绑定的主机地址")
    parser.add_argument("--port", type=int, default=8000, help="端口号")
    parser.add_argument("--reload", action="store_true", help="开发模式：代码变更时自动重载")

    args = parser.parse_args()

    print("=" * 60)
    print("Prompt Retro Engineer Web Server")
    print("=" * 60)
    print(f"\n服务地址: http://{args.host}:{args.port}")
    print(f"API 文档: http://{args.host}:{args.port}/api-docs")
    print(f"前端页面: http://{args.host}:{args.port}/ui\n")

    uvicorn.run(
        "server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info"
    )


if __name__ == "__main__":
    main()
