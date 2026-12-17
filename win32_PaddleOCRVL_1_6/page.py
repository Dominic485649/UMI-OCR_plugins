"""Controller for the PaddleOCR-VL document page.

The page owns only its MissionDocument queue and presentation/export state.
It never owns the llama-server process: both document parsing and screenshot
OCR use the plugin-level RuntimeService configured from global settings.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

from . import checks
from .checks import tr
from .runtime import tempRoot


class StructuredDocumentPage:
    # Page controllers are recreated on tab close. Task options live for this host process.
    _session_options = {}
    _exports = ThreadPoolExecutor(max_workers=1, thread_name_prefix="document-export")

    def sessionOptions(self):
        return self._session_options.copy()

    def setSessionOption(self, key, value):
        if isinstance(key, str) and key.startswith(("document.", "output.")) and type(value) in (str, int, float, bool):
            self._session_options[key] = value

    def __init__(self, ctrlKey, connector):
        self.ctrlKey = ctrlKey
        self.connector = connector
        self._missionId = ""
        self._callbackGeneration = 0
        self._projects = {}
        self._completed = {}
        self._exporting = False

    # ========================= 【qml → python】 =========================

    def initPlugin(self):
        try:
            from py_src.document.image_input import prepared_document_input
            from py_src.utils.image_formats import check_document_frame
            manifest = checks.loadManifest()
        except ImportError:
            return checks.fail(tr('此版 PaddleVL 需要 Umi-OCR 3.2.4 或更新版本，请同时更新本体。'))
        except Exception as exc:
            return checks.fail(tr('读取插件清单失败：{error}。插件目录可能不完整，请重新解压归档。', error=exc))
        return checks.ok(
            tr('文档解析页面已就绪。模型服务在【全局设置 → 插件管理】统一管理。'),
            pluginId=manifest.get("id", checks.PLUGIN_ID),
            pluginName=manifest.get("name", ""),
            version=manifest.get("version", ""),
            documentNameFilter=self._documentNameFilter(),
            dryRegionOptions=checks.documentDryRegionOptions(),
        )

    def checkLayoutModel(self, path):
        try:
            checks.layoutWorkerConfig({"pipeline.layoutModelDir": path})
        except checks.CheckError as exc:
            return checks.fail(exc.message, **exc.details)
        return checks.ok("")

    def parseDocuments(self, paths, values=None):
        paths = [str(path) for path in (paths or []) if str(path).strip()]
        if not paths:
            return tr('[Error] 没有选择任何文档。')
        mission = self._missionDocument()
        if mission is None:
            return tr('[Error] 无法访问宿主的结构化文档任务管理器。请确认宿主 API 2.9 已完整安装。')
        if self._missionId:
            return tr('[Error] 当前页面已有解析任务；请先取消或等待其完成。')
        from uuid import uuid4
        self._callbackGeneration += 1
        generation = self._callbackGeneration
        self._missionId = mission_id = str(uuid4())
        msnInfo = {
            "onStart": lambda _info: self._sendMission(generation, "onMissionStart", mission_id),
            "onGet": lambda _info, msn, result: self._sendMission(
                generation, "onMissionGet", mission_id, str(msn.get("path", "")), result),
            "onEnd": lambda _info, message: self._onEnd(generation, mission_id, message),
            "onProgress": lambda stage: self._sendMission(generation, "onMissionProgress", mission_id, str(stage)),
            "onPartial": lambda event: self._sendMission(generation, "onMissionPartial", mission_id, event),
            "argd": dict(values or {}),
            "_reserved_msnID": mission_id,
        }
        from py_src.document.projects import Project
        inputs = []
        for path in paths:
            project = self._projects.get(path)
            if project is None or Path(path).parent != project.path:
                project = Project()
            self._projects[path] = project
            inputs.append({"path": path, "assetOutputRoot": str(project.path / "assets")})
        msnInfo["_projectLeases"] = list(self._projects.values())
        missionId = mission.addMissionList(msnInfo, inputs)
        if isinstance(missionId, str) and missionId.startswith("[Error]"):
            self._missionId = ""
            return missionId
        return str(missionId)

    def pasteImage(self, imgID, values=None):
        """Materialize a clipboard image for MissionDocument without a second OCR path."""
        try:
            from py_src.image_controller.image_provider import PixmapProvider

            pixmap = PixmapProvider.getPixmap(str(imgID or ""))
            if not pixmap:
                return tr('[Error] 剪贴板图像已失效，请重新粘贴。')
            data = PixmapProvider.toBytes(pixmap)
            if not data:
                return tr('[Error] 无法读取剪贴板图像字节。')
            from py_src.document.projects import Project
            project = Project()
            fd, raw_path = tempfile.mkstemp(prefix="paste-", suffix=".png", dir=project.path)
            os.close(fd)
            path = Path(raw_path)
            path.write_bytes(data)
            self._projects[str(path)] = project
            mission_id = self.parseDocuments([str(path)], values)
            if isinstance(mission_id, str) and mission_id.startswith("[Error]"):
                return mission_id
            return checks.ok(
                tr('已准备剪贴板图像。'),
                missionId=str(mission_id),
                path=str(path),
            )
        except Exception as exc:
            return tr('[Error] 准备剪贴板图像失败：{error}', error=exc)

    def cancel(self):
        if not self._missionId:
            return checks.ok(tr('当前没有运行中的文档解析任务。'))
        mission = self._missionDocument()
        if mission is None:
            return checks.fail(tr('无法访问宿主的结构化文档任务管理器。'))
        mission.stopMissionList(self._missionId)
        return checks.ok(tr('已请求取消当前文档解析任务；共享模型服务会继续遵循全局生命周期策略。'))

    def startExport(self, path, outputDir, options, partial=None):
        # Complete results have already crossed the Qt bridge once. Keep the worker's
        # original snapshot instead of converting a multi-MB QML object back to Python.
        if self._exporting:
            return False
        result = partial or self._completed.get(os.path.normcase(path))
        projects = tuple(self._projects.values())
        self._exporting = True

        def run():
            try:
                reply = self.exportResult(result, outputDir, options, projects)
            except Exception as exc:
                reply = checks.fail(tr('导出失败：{error}。请确认目录可写、磁盘空间充足，且结果没有被其它程序占用。', error=exc))
            connector = self.connector
            if connector:
                connector.callFunc(self._exportFinished, path, reply)

        self._exports.submit(run)
        return True

    def _exportFinished(self, path, reply):
        self._exporting = False
        if self.connector:
            self.connector.callQml(self.ctrlKey, "onExportFinished", path, reply)

    def exportResult(self, result, outputDir, formatName="all", projects=None):
        """Export any selected formats from the same cached DocumentResultV1."""
        from .document_export import export_pdfs, is_picture
        if projects is None:
            projects = tuple(self._projects.values())
        if not isinstance(result, dict) or result.get("code") not in (100, 101):
            return checks.fail(tr('没有可导出的成功文档解析结果。请先完成一次解析。'))
        metadata = result.get("metadata") or {}
        source = Path(str(metadata.get("source") or ""))
        stem = self._safeStem(metadata.get("sourceStem") or source.stem)
        raw = str(outputDir or "").strip()
        destination = Path(raw).expanduser().absolute() if raw else source.parent / source.stem
        if not raw and (not source.is_absolute() or not source.is_file() or
                        any(source.parent == project.path for project in projects)):
            return checks.fail(tr('请先选择导出目录。'), chooseDirectory=True)
        if isinstance(formatName, dict):
            options = formatName
        else:
            legacy = str(formatName or "all").lower()
            options = {"formats": ["md", "json"] if legacy == "all" else [legacy]}
        formats = options.get("formats")
        suffixes = {"txt": ".md.txt", "md": ".md", "json": ".json",
                    "jsonl": ".jsonl", "layered": ".layered.pdf", "text": ".text.pdf"}
        if not isinstance(formats, list) or not formats or any(not isinstance(f, str) or f not in suffixes for f in formats):
            return checks.fail(tr("请至少勾选一种支持的导出格式。"))
        data = result.get("data") or {}
        pages = data.get("pages") or []
        if options.get("ignoreBlank"):
            pages = [page for page in pages if page.get("text", "").strip() or page.get("markdown", "").strip()
                     or page.get("resources") or any(block.get("content") or is_picture(block) or block.get("category") == "table"
                                                    for block in page.get("sourceBlocks", page.get("blocks")) or [])]
        if not pages:
            return checks.fail(tr("所选范围没有可导出的页面。"))
        markdown = str(result.get("markdown", data.get("markdown", "")) or "")
        exported, assets, created = {}, [], []
        try:
            if not raw:
                destination.mkdir(exist_ok=True)
            if not destination.is_dir() or any(node.is_symlink() or node.is_junction() for node in (destination, *destination.parents)):
                raise ValueError(tr("请选择有效的导出目录。"))
            with tempfile.TemporaryDirectory(prefix=".umi-export-", dir=destination) as work:
                stage = Path(work)
                refs = {}
                if set(formats) & {"txt", "md", "json", "jsonl"}:
                    assets, markdown, refs = self._copyAssets(data.get("assets") or [], destination, stem, markdown, created)
                pending, pdfs = {}, {}
                for fmt in dict.fromkeys(formats):
                    name = stem + suffixes[fmt]
                    path = stage / name
                    target = destination / name
                    if target.is_symlink() or target.is_junction() or (target.exists() and not target.is_file()):
                        raise ValueError(tr("目标文件不可替换：{path}", path=target))
                    if fmt in ("txt", "md"):
                        self._atomicText(path, markdown)
                    elif fmt == "json":
                        portable = self._replaceResources(result, refs)
                        portable["markdown"] = portable["data"]["markdown"] = markdown
                        portable["data"]["assets"] = assets
                        portable["data"]["pages"] = self._replaceResources(pages, refs)
                        portable["metadata"]["pageCount"] = len(pages)
                        self._atomicText(path, json.dumps(portable, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
                    elif fmt == "jsonl":
                        with path.open("w", encoding="utf-8", newline="\n") as stream:
                            for page in pages:
                                stream.write(json.dumps(self._replaceResources(page, refs), ensure_ascii=False, allow_nan=False) + "\n")
                    else:
                        pdfs[fmt] = path
                    pending[target] = path
                    exported["markdown" if fmt == "md" else fmt] = str(target)
                if pdfs:
                    export_pdfs(pdfs, source, pages)
                backups, installed = {}, []
                try:
                    for target, prepared in pending.items():
                        if target.exists():
                            backup = stage / (target.name + ".previous")
                            os.replace(target, backup)
                            backups[target] = backup
                        os.replace(prepared, target)
                        installed.append(target)
                except OSError:
                    for target in reversed(installed):
                        target.unlink()
                    for target, backup in backups.items():
                        os.replace(backup, target)
                    raise
        except Exception as exc:
            for path in reversed(created):
                path.unlink(missing_ok=True)
            return checks.fail(tr('导出失败：{error}。请确认目录可写、磁盘空间充足，且结果没有被其它程序占用。', error=exc))
        return checks.ok(tr('已导出 {items}。', items='、'.join(Path(path).name for path in exported.values())),
                         **exported, directory=str(destination), assets=assets)

    def close(self):
        # The page must never stop the shared service.  Cancelling a page-owned
        # MissionDocument task is safe and avoids callbacks targeting a deleted
        # QML object.
        self._callbackGeneration += 1
        self.cancel()
        self.connector = None
        self.releaseProjects()

    def releaseProjects(self):
        self._projects.clear()
        self._completed.clear()

    # ========================= 【任务回调】 =========================

    def _onEnd(self, generation, mission_id, message):
        if generation != self._callbackGeneration:
            return
        self._missionId = ""
        self._sendMission(generation, "onMissionEnd", mission_id, str(message))

    def _sendMission(self, generation, funcName, *args):
        if not self.connector or generation != self._callbackGeneration:
            return
        # 先冻结结果，再在 Qt 实际交付时复核，避免旧任务回调覆盖新任务。
        try:
            self.connector.callFunc(self._deliverMission, generation, funcName, *deepcopy(args))
        except Exception:
            pass

    def _deliverMission(self, generation, funcName, *args):
        if self.connector and generation == self._callbackGeneration:
            if funcName == "onMissionStart":
                self._completed.clear()
            elif funcName == "onMissionGet":
                _, path, result = args
                if isinstance(result, dict) and result.get("code") in (100, 101):
                    self._completed[os.path.normcase(path)] = result
            self.connector.callQml(self.ctrlKey, funcName, *args)

    # ========================= 【内部】 =========================

    @staticmethod
    def _missionDocument():
        try:
            from py_src.mission.mission_document import MissionDocument

            return MissionDocument
        except Exception:
            return None

    @staticmethod
    def _documentNameFilter():
        from py_src.utils.image_formats import document_name_filter
        return document_name_filter()

    @staticmethod
    def _safeStem(value):
        value = "".join(char if char.isalnum() or char in "-_ ." else "_" for char in str(value)).strip(" .")
        return value or "structured_document"

    @staticmethod
    def _atomicText(path, content):
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        )
        temporary = Path(handle.name)
        try:
            with handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        except Exception:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    @staticmethod
    def _copyAssets(records, destination, stem, markdown, created=None):
        if not records:
            return [], markdown, {}
        assetsDir = destination / f"{stem}_assets"
        copied = []
        references = {}
        for record in records:
            if not isinstance(record, dict):
                continue
            source = Path(str(record.get("path") or ""))
            if not source.is_file():
                raise FileNotFoundError(
                    tr('文档资源已不存在，无法导出：{path}。请重新解析该文档后再导出。', path=source)
                )
            name = Path(str(record.get("name") or source.name)).name or source.name
            for node in (assetsDir, *assetsDir.parents):
                if node.is_symlink() or node.is_junction():
                    raise ValueError("ASSET_OUTPUT_INVALID: linked export directory")
            assetsDir.mkdir(parents=True, exist_ok=True)
            with source.open("rb") as stream:
                sourceHash = hashlib.file_digest(stream, "sha256").digest()
            target = assetsDir / name
            number = 2
            while target.exists():
                if target.is_symlink() or target.is_junction():
                    raise ValueError("ASSET_OUTPUT_INVALID: linked export file")
                # 再次导出同一结果复用相同字节，MD 与兼容 TXT 的相对资源引用保持一致。
                if target.is_file() and target.stat().st_size == source.stat().st_size:
                    with target.open("rb") as stream:
                        if hashlib.file_digest(stream, "sha256").digest() == sourceHash:
                            break
                target = assetsDir / f"{Path(name).stem}_{number}{Path(name).suffix}"
                number += 1
            if not target.exists():
                handle = tempfile.NamedTemporaryFile(dir=assetsDir, prefix=".asset-", suffix=".tmp", delete=False)
                temporary = Path(handle.name)
                handle.close()
                try:
                    shutil.copy2(source, temporary)
                    os.replace(temporary, target)
                    if created is not None:
                        created.append(target)
                except Exception:
                    try:
                        temporary.unlink(missing_ok=True)
                    except OSError:
                        pass
                    raise
            relative = f"{assetsDir.name}/{target.name}"
            for reference in (record.get("uri"), source.resolve().as_uri(), record.get("source"), *record.get("sourceReferences", [])):
                if reference:
                    normalized = str(reference).replace("\\", "/")
                    if references.setdefault(normalized, relative) != relative:
                        references[normalized] = None
            references[str(source)] = references[source.as_posix()] = relative
            # The export is portable: do not retain a machine-specific
            # absolute path in its JSON.  Markdown and page resources both
            # use this same relative reference beside the exported .md/.json.
            copied.append({
                "id": record.get("id"), "name": target.name,
                "path": relative, "relativePath": relative, "uri": relative,
                "source": record.get("source"),
            })
        # Same source on different pages is legitimate only with a unique URI.
        for ref in list(references):
            if references[ref] is None:
                if ref in markdown:
                    raise ValueError(tr('无法唯一关联图片：{reference}', reference=ref))
                del references[ref]
        return copied, StructuredDocumentPage._replaceResources(markdown, references), references

    @staticmethod
    def _replaceResources(value, references, key=None):
        """Return a JSON-safe copy with temporary asset references made relative."""
        # ``source`` is provenance, not a live resource locator.  Preserve it
        # verbatim so downstream software can still correlate an exported
        # asset with the name reported by Paddle.
        if key == "source":
            return value
        if isinstance(value, str):
            result = value
            # Longest first prevents a short source path from partially
            # replacing a longer file URI that contains the same name.
            for source, relative in sorted(references.items(), key=lambda item: len(item[0]), reverse=True):
                result = result.replace(source, relative)
            return result
        if isinstance(value, list):
            return [StructuredDocumentPage._replaceResources(item, references) for item in value]
        if isinstance(value, dict):
            return {
                childKey: StructuredDocumentPage._replaceResources(item, references, childKey)
                for childKey, item in value.items()
            }
        return value
