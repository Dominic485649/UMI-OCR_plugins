"""在全新重装的候选上检查 PaddleVL 两种能力和共享服务衔接。"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import threading
import time


PLUGIN = 'win32_PaddleOCRVL_1_6'
GGUF = {'main': '01583c92c074f87c87b6b79f40097848fdc79c752eb312dd77dfed4af61414ac',
        'mmproj': '7562bdda11508e21e988791409a01b2e65a7e7dd97d8ecd5baec475ec76ab567'}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def bootstrap(args):
    args.output.mkdir()
    tmp = args.output / 'tmp'
    tmp.mkdir()
    cache = args.output / 'cache'
    cache.mkdir()
    os.chdir(args.output)
    os.environ.update(TMP=str(tmp), TEMP=str(tmp), HF_HOME=str(cache), PADDLE_PDX_CACHE_HOME=str(cache),
                      PADDLE_HOME=str(cache), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK='True', NO_PROXY='127.0.0.1,localhost,::1',
                      CUDA_CACHE_PATH=str(cache), UMI_PLUGIN_LANGUAGE='zh_CN')
    def private_network_only(event, values):
        if (event == 'socket.connect' and isinstance(values[1], tuple) and values[1][0] not in ('127.0.0.1', '::1')
                or event == 'socket.getaddrinfo' and values[0] not in (None, '127.0.0.1', '::1', 'localhost')):
            raise RuntimeError('文档测试不访问外部网络。')
    sys.addaudithook(private_network_only)
    data = args.install / 'UmiOCR-data'
    sys.path.insert(0, str(data))
    from runtime_archive_bootstrap import prepare_archives
    from shared_runtime_bootstrap import host_groups, dll_paths

    archives = prepare_archives(data, kind='host')
    groups = host_groups(data, [Path(item) for item in archives])
    sys.path[:0] = [*archives, *(str(group.site) for group in groups)]
    sys.path.extend([str(data / 'site-packages'), str(data / 'plugins')])
    return [os.add_dll_directory(str(path)) for path in dll_paths(groups)]


def write_json(path, value):
    raw = json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')
    if len(raw) > 16 * 1024**2:
        raise ValueError(f'验收结果违规超出 16 MiB：{path.name}（{len(raw)} 字节）')
    with path.open('xb') as out:
        out.write(raw + b'\n')


def valid_id(value):
    return type(value) is int and value >= 0 or isinstance(value, str) and bool(value)


def documentary_summary(result, pages, *, required=(), want_assets=False):
    payload = result.get('data')
    if result.get('code') != 100 or result.get('partial') or not isinstance(payload, dict):
        return {'passed': False, 'code': result.get('code'), 'warnings': result.get('warnings'), 'error': result.get('errorType')}
    data_pages, blocks, assets = (payload.get(key, []) for key in ('pages', 'blocks', 'assets'))
    numbered = [page.get('page') for page in data_pages]
    labels = {block.get('label') or block.get('layoutLabel') or block.get('category') for block in blocks}
    categories = {block.get('category') for block in blocks}
    ids = [(b.get('page'), b.get('id')) for b in blocks]
    global_ids = [b.get('globalId') for b in blocks]
    shape_ok = (bool(ids) and all(page in pages and valid_id(key) for page, key in ids) and len(ids) == len(set(ids))
                and all(valid_id(key) for key in global_ids) and len(global_ids) == len(set(global_ids)))
    layout = [box for page in data_pages for box in (page.get('layout') or {}).get('boxes', [])]
    polygons_ok = bool(layout) and all(
        type(b.get('cls_id')) is int and len(b.get('coordinate', [])) == 4
        and len(b.get('polygon_points', [])) >= 4 and 0 <= b['score'] <= 1 for b in layout)
    no_pixels = all('input_img' not in (page.get('layout') or {})
                    and 'input_img' not in (page.get('raw', {}).get('layout_det_res') or {}) for page in data_pages)
    combined = str(result.get('markdown') or '')
    asset_ids = [asset.get('id') for asset in assets]
    resource_ok = ((not want_assets or bool(assets)) and len(asset_ids) == len(set(asset_ids))
                   and all(valid_id(asset.get('id')) and isinstance(asset.get('uri'), str) and asset['uri'] in combined
                           and Path(asset['path']).is_file() for asset in assets)
                   and {a.get('id') for page in data_pages for a in page.get('resources', [])} == set(asset_ids))
    warnings = result.get('warnings', [])
    passed = (result.get('metadata', {}).get('schema') == 'DocumentResultV1' and payload.get('schemaVersion') == 1
              and numbered == pages and shape_ok and polygons_ok and no_pixels and bool(combined.strip()) and resource_ok
              and set(required) <= (labels | categories | {b.get('label') for b in layout})
              and not any('跨页重组失败' in str(warning) for warning in warnings))
    return {'passed': passed, 'pages': numbered, 'blocks': len(blocks), 'labels': sorted(str(x) for x in labels),
            'categories': sorted(str(x) for x in categories), 'assets': len(assets), 'polygons': len(layout),
            'assetReferences': resource_ok, 'idsDistinct': shape_ok, 'noPagePixelsInJson': no_pixels, 'warnings': warnings}


def table_pages(output):
    import cv2
    import numpy as np
    from PIL import Image

    images = []
    for i in range(2):
        page = np.full((1272, 1056, 3), 255, np.uint8)
        top = 760 if i == 0 else 120
        if i == 0:
            cv2.putText(page, 'REGIONAL LEDGER', (100, 168), 0, 2.25, (35, 35, 35), 4, cv2.LINE_AA)
            cv2.putText(page, 'Data summary', (100, 264), 0, 1.5, (30, 30, 30), 3, cv2.LINE_AA)
        for y in range(top, top + 376, 75):
            cv2.line(page, (100, y), (950, y), (0, 0, 0), 3)
        for x in (100, 382, 667, 950):
            cv2.line(page, (x, top), (x, top + 375), (0, 0, 0), 3)
        for row in range(5):
            for col, x in enumerate((122, 401, 694)):
                name = ('Region', 'Quantity', 'Value')[col] if row == 0 else (
                    f'Zone {row + i * 4}' if col == 0 else str((row + i * 4) * (10 + col)))
                cv2.putText(page, name, (x, top + row * 75 + 54), 0, 1.15, (35, 35, 35), 2, cv2.LINE_AA)
        images.append(Image.fromarray(page))
    images[0].save(output, save_all=True, append_images=images[1:], compression='tiff_deflate')
    for img in images:
        img.close()


def dense_table(output):
    """生成必然超过低试验输出上限的表格，以及独立的可完成文本块。"""
    import cv2
    import numpy as np

    page = np.full((960, 1280, 3), 255, np.uint8)
    cv2.putText(page, 'RECORDS OVERVIEW', (86, 117), 0, 1.6, (25, 25, 25), 3, cv2.LINE_AA)
    cv2.putText(page, 'The table lists twelve groups.', (86, 169), 0, 1.05, (30, 30, 30), 2, cv2.LINE_AA)
    for y in range(238, 863, 48):
        cv2.line(page, (88, y), (1192, y), (20, 20, 20), 2)
    for x in range(88, 1193, 184):
        cv2.line(page, (x, 238), (x, 862), (20, 20, 20), 2)
    for row in range(13):
        for col in range(6):
            value = ('Group', 'Received', 'Handled', 'Pending', 'Value', 'Change')[col] if row == 0 else str(1000 + (row * 10 + col) * 13)
            cv2.putText(page, value, (103 + col * 184, 271 + row * 48), 0, .84, (19, 30, 52), 2, cv2.LINE_AA)
    if not cv2.imwrite(str(output), page):
        raise ValueError('无法生成部分结果验证样本。')


def seal_page(output):
    """虚构的本地验收章，不使用用户文档或真实机构名称。"""
    import math
    from PIL import Image, ImageDraw, ImageFont

    font = Path(os.environ['SystemRoot']) / 'Fonts/msyh.ttc'
    if not font.is_file():
        raise FileNotFoundError('缺少生成印章验收样本所需的本机字体。')
    with Image.new('RGB', (1100, 900), 'white') as img:
        draw = ImageDraw.Draw(img)
        draw.text((105, 125), '文档解析样例', font=ImageFont.truetype(str(font), 54), fill='#151515')
        draw.text((105, 270), '这是一份用于文字与印章识别的测试页面。', font=ImageFont.truetype(str(font), 34), fill='#262626')
        x, y, radius = 735, 655, 133
        red = '#c72029'
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=red, width=8)
        seal = ImageFont.truetype(str(font), 35)
        for char, angle in zip('文档解析测试专用', range(-74, 75, 21), strict=True):
            arc = math.radians(angle)
            with Image.new('RGBA', (54, 54)) as char_img:
                ImageDraw.Draw(char_img).text((27, 27), char, font=seal, fill=red, anchor='mm')
                with char_img.rotate(-angle, resample=Image.Resampling.BICUBIC, expand=True) as glyph:
                    img.paste(glyph, (round(x + 94 * math.sin(arc) - glyph.width / 2),
                                      round(y - 94 * math.cos(arc) - glyph.height / 2)), glyph)
        draw.text((x, y + 12), '★', font=ImageFont.truetype(str(font), 77), fill=red, anchor='mm')
        draw.text((x, y + 74), '测试章', font=seal, fill=red, anchor='mm')
        img.save(output, 'PNG')


def run(args):
    from win32_PaddleOCRVL_1_6 import api, health, ocr_api, runtime
    from win32_PaddleOCRVL_1_6.checks import layoutWorkerConfig, usesWinML

    if not usesWinML():
        raise ValueError('不能把旧 Paddle 配置当作 WinML 测试。')
    models = {'main': args.main, 'mmproj': args.mmproj}
    if {name: sha(path) for name, path in models.items()} != GGUF:
        raise ValueError('主 GGUF 或 mmproj 与本轮承诺的固定模型不符。')
    with socket.socket() as binding:
        binding.bind(('127.0.0.1', 0))
        port = binding.getsockname()[1]
    props = {'service.port': port, 'service.mainModel': str(args.main), 'service.mmprojModel': str(args.mmproj),
             'resources.contextLength': int(os.getenv('TEST_CTX',16384)), 'resources.slots': 1, 'resources.timeoutSeconds': 90,
             'resources.startupTimeoutSeconds': 150, 'resources.maxOutputTokens': int(os.getenv('TEST_OUT',4096)), 'resources.batchSize': int(os.getenv('TEST_BATCH',2048)), 'undistort': os.getenv('TEST_WARP')!='off',
             'lifecycle.autoStopMode': 'never'}
    args_doc = {**props, 'pipeline.layoutModelDir': str(args.layout), 'pipeline.layoutDevice': 'gpu',
                'pipeline.layoutAdapterIndex': args.layout_adapter, 'mergeTables': True,
                'relevelTitles': True, 'exportAssets': True}
    service = runtime.getService()
    spotting, document = ocr_api.Api(props), api.Api(args_doc)
    spotting._runtime = document._runtime = service
    report = {'pluginSha256': sha(args.install / 'UmiOCR-data/plugins/win32_PaddleOCRVL_1_6/umi-plugin.json'), 'models': GGUF,
              'layoutAdapterRequested': args.layout_adapter, 'health': health.check(), 'cases': {}, 'passed': False}
    case = report['cases']
    try:
        error = spotting.start({})
        case['spottingStartupWithoutLayout'] = {'passed': not error, 'error': error}
        if error:
            return report
        resident = service.get_status()['pid']
        found = spotting.runPath(args.spotting)
        write_json(args.output / 'spotting.json', found)
        items = found.get('data') or []
        expected = ('invoice123456', 'total987.65', 'windowsml')
        actual = [''.join(item.get('text', '').split()).casefold() for item in items if isinstance(item, dict)]
        case['spotting'] = {'passed': found.get('code') == 100 and not found.get('partial') and tuple(actual) == expected
                            and all(len(item.get('box', [])) == 4 and len(item.get('polygon', [])) >= 4
                                    and 'score' in item and item['score'] is None for item in items),
                            'blocks': len(items), 'code': found.get('code'), 'texts': actual}
        spotting.release()
        error = document.start({})
        case['documentStartup'] = {'passed': not error and resident > 0 and service.get_status()['pid'] == resident, 'error': error}
        if error:
            return report
        started = time.perf_counter()
        result = document.parseDoc({'path': str(args.complex), 'assetOutputRoot': str(args.output / 'complex-assets'), 'taskTimeoutSeconds': 180})
        write_json(args.output / 'complex-document.json', result)
        case['complexGpu'] = documentary_summary(result, [1], required={'table', 'formula', 'chart', 'image', 'title', 'text'}, want_assets=True)
        case['complexGpu']['seconds'] = round(time.perf_counter() - started, 2)
        sample = args.output / '跨页表格.tiff'
        table_pages(sample)
        result = document.parseDoc({'path': str(sample), 'assetOutputRoot': str(args.output / 'table-assets'), 'taskTimeoutSeconds': 180})
        write_json(args.output / 'table-document.json', result)
        case['twoPageGpu'] = documentary_summary(result, [1, 2], required={'table'})
        case['twoPageGpu']['documentPostprocess'] = result.get('metadata', {}).get('documentPostprocess', False)
        case['twoPageGpu']['passed'] &= case['twoPageGpu']['documentPostprocess'] is True
        tables = [b for b in (result.get('data') or {}).get('blocks', []) if b.get('category') == 'table'] if result.get('code') == 100 else []
        case['crossPageMergeObserved'] = {'passed': any(b.get('page') == 2 and not b.get('content') for b in tables)
                                          and any(b.get('page') == 1 and 'Zone 8' in b.get('content', '') for b in tables)}
        title_heading = [line for line in result.get('markdown', '').splitlines()
                         if line.startswith('#') and 'REGIONAL LEDGER' in line.upper()]
        case['titleMarkdown'] = {'passed': bool(title_heading), 'heading': title_heading}
        seal = args.output / 'seal-fixture.png'
        try:
            seal_page(seal)
        except FileNotFoundError as exc:
            case['sealRegion'] = {'passed': False, 'state': 'NOT_RUN', 'error': str(exc)}
        else:
            result = document.parseDoc({'path': str(seal), 'assetOutputRoot': str(args.output / 'seal-assets'), 'taskTimeoutSeconds': 120})
            write_json(args.output / 'seal-document.json', result)
            check = documentary_summary(result, [1], required={'seal', 'text'})
            contents = [b.get('content', '') for b in (result.get('data') or {}).get('blocks', [])
                        if b.get('label') == 'seal'] if result.get('code') == 100 else []
            check['sealText'] = contents
            check['passed'] &= any('测试' in value for value in contents)
            case['sealRegion'] = check
        error = document.start({'pipeline.layoutDevice': 'cpu'})
        if error:
            case['documentCpuLayout'] = {'passed': False, 'error': error}
        else:
            result = document.parseDoc({'path': str(args.multicolumn), 'assetOutputRoot': str(args.output / 'cpu-assets'), 'taskTimeoutSeconds': 120})
            write_json(args.output / 'multicolumn-cpu.json', result)
            case['documentCpuLayout'] = documentary_summary(result, [1], required={'text', 'table'})
        try:
            layoutWorkerConfig({**args_doc, 'pipeline.layoutModelDir': str(args.output / 'missing-layout')})
        except Exception as exc:
            case['missingLayout'] = {'passed': getattr(exc, 'errorType', None) == 'LAYOUT_MODEL_MISSING', 'errorType': getattr(exc, 'errorType', None)}
        else:
            case['missingLayout'] = {'passed': False}
        # 只由实际请求的版面阶段触发取消，不认启动 worker 的「加载版面模型」。
        from win32_PaddleOCRVL_1_6.checks import tr
        event = threading.Event()
        def progress(stage):
            if stage == tr('检测版面与裁剪区域'):
                event.set()
        abort = {}
        document.on_progress = progress
        error = document.start({})
        if not error:
            event.clear()
            process = document._worker.process
            thread = threading.Thread(target=lambda: abort.update(document.parseDoc({'path': str(args.complex), 'taskTimeoutSeconds': 90})), daemon=True)
            thread.start()
            observed = event.wait(20)
            document.cancel()
            thread.join(10)
            worker_stopped = process.poll() is not None and document._worker.process is None
            status = service.get_status()
            service_unchanged = status['pid'] == resident and status['activeLeases'] == 0 and status['waitingRequests'] == 0
            case['cancelDocument'] = {'passed': observed and not thread.is_alive() and abort.get('errorType') == 'CANCELLED'
                                      and worker_stopped and service_unchanged, 'observedStage': observed,
                                      'requestReturned': not thread.is_alive(), 'errorType': abort.get('errorType'),
                                      'workerStopped': worker_stopped, 'reusedServiceAndReleasedLease': service_unchanged}
        else:
            case['cancelDocument'] = {'passed': False, 'error': error}
        partial_input = args.output / 'dense-table-fixture.png'
        dense_table(partial_input)
        error = document.start({'maxOutputTokens': 256, 'exportAssets': False})
        if error:
            case['partialRegion'] = {'passed': False, 'error': error}
        else:
            result = document.parseDoc({'path': str(partial_input), 'taskTimeoutSeconds': 150})
            write_json(args.output / 'partial-document.json', result)
            failures = result.get('metadata', {}).get('partialBlocks', [])
            blocks = result['data'].get('blocks', []) if result.get('code') == 100 else []
            failed_tables = {failure.get('id') for failure in failures if failure.get('category') == 'table'
                             and 'OUTPUT_TRUNCATED' in failure.get('error', '')}
            table_kept = any(b.get('category') == 'table' and b.get('id') in failed_tables
                             and not b.get('content') and len(b['polygon']) >= 4 for b in blocks)
            text_kept = any('twelve groups' in b.get('content', '').casefold() for b in blocks)
            case['partialRegion'] = {'passed': result.get('code') == 100 and result.get('partial') is True and table_kept and text_kept,
                                     'code': result.get('code'), 'partial': result.get('partial'), 'tableKept': table_kept,
                                     'textKept': text_kept, 'failures': failures}
        report['passed'] = report['health']['ok'] and all(value['passed'] for value in case.values())
        return report
    finally:
        spotting.release()
        document.release()
        report['serviceStopped'] = bool(service.stop_owned().get('ok'))
        write_json(args.output / 'results.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('install', 'layout', 'main', 'mmproj', 'spotting', 'complex', 'multicolumn', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--layout-adapter', type=int, default=-1, help='DirectML 版面适配器；不改变 llama.cpp 设备')
    args = parser.parse_args()
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.absolute())
    dlls = bootstrap(args)
    import subprocess
    with (args.output/"memory.csv").open("w") as log:
        monitor = subprocess.Popen(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits","-lms","100"],stdout=log)
        try:
            result = run(args)
        finally:
            monitor.terminate()
            monitor.wait()
    print(json.dumps(result['cases'], ensure_ascii=False), flush=True)
    raise SystemExit(0 if result['passed'] and result.get('serviceStopped') else 2)
