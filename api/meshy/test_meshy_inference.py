import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest

_spec = importlib.util.spec_from_file_location("meshy_7_1", Path(__file__).parent / "meshy-7-1" / "__init__.py")
_package = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _package
_spec.loader.exec_module(_package)
inference = importlib.import_module("meshy_7_1.inference")


@pytest.fixture
def make_app(monkeypatch):
    monkeypatch.setenv("MESHY_API_KEY", "test-key")
    real_client = httpx.AsyncClient
    monkeypatch.setattr(inference.asyncio, "sleep", AsyncMock())

    async def make_app(handler):
        def client(**kwargs):
            return real_client(transport=httpx.MockTransport(handler), **kwargs)

        monkeypatch.setattr(inference.httpx, "AsyncClient", client)
        app = inference.App()
        await app.setup(None)
        app._download = AsyncMock(side_effect=lambda url, suffix: f"/tmp/download{suffix}")
        return app

    return make_app


@pytest.mark.parametrize(
    ("mode", "should_texture", "image_count", "format"),
    [("text", True, 0, "glb"), ("text", False, 0, "stl"), ("image", True, 1, "fbx"), ("multi-image", True, 3, "3mf")],
)
def test_run(make_app, monkeypatch, mode, should_texture, image_count, format):
    monkeypatch.setattr(inference, "data_uri", lambda path: f"image:{Path(path).name}")
    images = [inference.File(path=f"view-{i}.png") for i in range(image_count)]
    options = {
        "format": format,
        "should_texture": should_texture,
        "texture_prompt": "blue paint",
        "texture_image": inference.File(path="reference.png"),
        "target_polycount": 5000,
    }
    if images:
        options.update(images=images, pose_mode="a-pose", auto_size=True, origin_at="center", should_remesh=True, topology="quad")
    else:
        options["prompt"] = " a vase "
    input_data = inference.AppInput(**options)
    statuses = iter([
        httpx.Response(200, json={"status": "PENDING", "progress": 0, "output": None}, headers={"Retry-After": "2"}),
        httpx.Response(200, json={"status": "IN_PROGRESS", "progress": 25, "output": None}),
        httpx.Response(200, json={
            "status": "SUCCEEDED",
            "progress": 100,
            "consumed_credits": 30 if should_texture else None,
            "output": {
                "model_urls": {format: "https://assets.example/model"},
                "thumbnail_url": "https://assets.example/preview" if should_texture else None,
                "texture_urls": [{"base_color": "https://assets.example/color", "normal": None}] if should_texture else None,
            },
        }),
    ])
    calls = []

    def handler(request):
        calls.append((request.method, request.url.path))
        assert request.headers["User-Agent"] == "inference-sh-grid/1.0"
        if request.method == "GET":
            return next(statuses)
        body = json.loads(request.content)
        assert body["ai_model"] == "meshy-7.1"
        assert body["target_formats"] == [format]
        assert body["should_texture"] is should_texture
        assert "mode" not in body
        assert "preview_task_id" not in body
        assert "texture_image_url" not in body
        if should_texture:
            assert body["texture_model"] == "meshy-7"
            assert body["texture_prompt"] == "blue paint"
        else:
            assert "texture_model" not in body
            assert "texture_prompt" not in body
        if images:
            assert body["pose_mode"] == "a-pose"
            assert body["origin_at"] == "center"
            assert body["topology"] == "quad"
            assert body["target_polycount"] == 5000
        else:
            assert body["prompt"] == "a vase"
            assert not {"pose_mode", "origin_at", "topology", "target_polycount", "image_enhancement"} & body.keys()
        if image_count == 1:
            assert body["image_url"] == "image:view-0.png"
            assert "image_urls" not in body
        elif image_count:
            assert body["image_urls"] == [f"image:view-{i}.png" for i in range(image_count)]
            assert "image_url" not in body
        return httpx.Response(
            202,
            json={"id": "task-id", "result": "legacy-id"} if mode == "text" else {"id": "task-id"},
            headers={"Retry-After": "3", "Location": "/openapi/v2/text-to-3d/legacy-id"},
        )

    async def run():
        app = await make_app(handler)
        try:
            output = await app.run(input_data)
            assert output.model.path == f"/tmp/download.{format}"
            assert bool(output.thumbnail) is should_texture
            assert len(output.textures) == int(should_texture)
            assert output.output_meta.outputs[0].extra["credits"] == (30 if should_texture else None)
            assert app.task_path is None
        finally:
            await app.unload()

    asyncio.run(run())
    assert calls == [("POST", f"/openapi/v2/{mode}-to-3d"), *[("GET", "/openapi/v2/tasks/task-id")] * 3]
    assert [call.args[0] for call in inference.asyncio.sleep.await_args_list] == [3, 2, 5]


@pytest.mark.parametrize(
    ("task", "message"),
    [
        ({"status": "FAILED", "task_error": {"message": "bad input"}}, "bad input"),
        ({"status": "CANCELED", "task_error": None}, "canceled"),
        ({"status": "SUCCEEDED", "output": None}, "returned no glb model"),
    ],
)
def test_run_errors(make_app, task, message):
    def handler(request):
        if request.method == "POST":
            return httpx.Response(202, json={"id": "task-id"})
        assert request.url.path == "/openapi/v2/tasks/task-id"
        return httpx.Response(200, json=task)

    async def run():
        app = await make_app(handler)
        try:
            with pytest.raises(inference.UpstreamError, match=message):
                await app.run(inference.AppInput(prompt="a vase"))
            app._download.assert_not_awaited()
        finally:
            await app.unload()

    asyncio.run(run())
    inference.asyncio.sleep.assert_awaited_once_with(5)


@pytest.mark.parametrize("status", [200, 409])
def test_cancel(make_app, status, caplog):
    calls = []

    def handler(request):
        calls.append((request.method, request.url.path))
        if request.method == "POST":
            return httpx.Response(202, json={"id": "task-id"})
        return httpx.Response(status)

    async def run():
        app = await make_app(handler)
        try:
            assert await app.on_cancel() is True
            await app._create("/multi-image-to-3d", {})
            assert await app.on_cancel() is True
        finally:
            await app.unload()

    asyncio.run(run())
    assert calls == [("POST", "/openapi/v2/multi-image-to-3d"), ("DELETE", "/openapi/v2/tasks/task-id")]
    assert "cancel " not in caplog.text
