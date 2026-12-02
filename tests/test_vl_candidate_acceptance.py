"""候选验收工具自检；只使用本轮小型合成数据，不启动 GPU 或正式构建。"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


class AcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=WORK)
        self.root = Path(self.temporary.name)
        self.addCleanup(self.temporary.cleanup)

    def test_gpu_is_explicitly_gated_before_reading_inputs(self):
        with self.assertRaisesRegex(ValueError,"GPU inference is disabled"):
            TOOL.gpu(SimpleNamespace(execute_gpu=False))

    def test_gpu_case_selector_keeps_default_and_allows_document_only(self):
        self.assertEqual(TOOL.selected_gpu_cases(None), ["ordinary","dense","long","selected-document"])
        self.assertEqual(TOOL.selected_gpu_cases(["selected-document"]), ["selected-document"])
        self.assertEqual(TOOL.selected_gpu_cases(["selected-document","ordinary"]), ["ordinary","selected-document"])
        for values in ([], ["missing"], ["selected-document","selected-document"]):
            with self.assertRaises(ValueError):
                TOOL.selected_gpu_cases(values)

    def test_gpu_parser_document_only_keeps_explicit_execution_gate(self):
        args = TOOL.parser().parse_args(["gpu","--inputs","inputs.json","--output","doc-audit","--csv-sha256","a"*64,"--contexts","8192","--cases","selected-document"])
        self.assertEqual(args.cases, ["selected-document"])
        self.assertFalse(args.execute_gpu)
        self.assertEqual(args.deadline_seconds, 540)

    def test_document_only_context_gate_still_requires_original_metrics(self):
        case = {"id":"selected-document","metrics":{"passed":True},"sameServerPid":True,"progressOnlySelectedPage":True}
        report = {"errors":[],"resources":{"available":True,"treeWorkingSetBaselineBytes":1,"wholeDeviceVramPeakBytes":2},"cases":[case]}
        self.assertTrue(TOOL.gpu_context_passed(report, ["selected-document"]))
        self.assertFalse(TOOL.gpu_context_passed(report, ["ordinary","dense","long","selected-document"]))
        for bad in ({**case,"metrics":{"passed":False}}, {**case,"sameServerPid":False}, {**case,"progressOnlySelectedPage":False}):
            self.assertFalse(TOOL.gpu_context_passed({**report,"cases":[bad]}, ["selected-document"]))
        self.assertFalse(TOOL.gpu_context_passed({**report,"errors":["real failure"]}, ["selected-document"]))

    def test_matrix_deadline_cancels_only_bound_api_and_refuses_new_calls(self):
        import threading
        import time
        cancelled = threading.Event()
        api = SimpleNamespace(cancel=cancelled.set,runPath=lambda path:path)
        guard = TOOL.AcceptanceDeadline(60)
        try:
            self.assertIs(guard.bind(api),api)
            self.assertEqual(api.runPath("fixture"),"fixture")
            guard.deadline = time.monotonic()-1
            self.assertTrue(cancelled.wait(2))
            with self.assertRaisesRegex(TimeoutError,"global deadline"):
                api.runPath("must not start")
            with self.assertRaises(TimeoutError):
                guard.bind(SimpleNamespace(cancel=lambda:None))
        finally:
            report = guard.stop()
        self.assertTrue(report["expired"])
        self.assertEqual(report["cancellationErrors"],[])

    def test_all_acceptance_cache_roots_are_owned_and_offline(self):
        import os
        scratch=self.root/"work"
        scratch.mkdir()
        original_home=os.environ.get("USERPROFILE")
        environment=TOOL.acceptance_environment(scratch,self.root/"bundle",sys.executable)
        for key in ("TEMP","TMP","CUDA_CACHE_PATH","HF_HOME","PADDLE_HOME","PADDLE_PDX_CACHE_HOME","USERPROFILE","APPDATA","LOCALAPPDATA"):
            self.assertTrue(Path(environment[key]).is_relative_to(scratch))
        self.assertEqual(environment["HF_HUB_OFFLINE"],"1")
        self.assertEqual(environment["TRANSFORMERS_OFFLINE"],"1")
        self.assertEqual(os.environ.get("USERPROFILE"),original_home)

    def test_worker_offline_guard_blocks_remote_before_dns(self):
        import os
        import subprocess
        log=self.root/"network-events.jsonl"
        environment=os.environ.copy()
        environment["UMI_VL_ACCEPTANCE_NETWORK_LOG"]=str(log)
        result=subprocess.run([sys.executable,"-I","-B",str(Path(TOOL.__file__).with_name("vl_offline_worker.py")),"--self-test"],
            capture_output=True,text=True,encoding="utf-8",env=environment,timeout=10)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertTrue(json.loads(result.stdout)["externalResolutionBlockedBeforeNetwork"])
        events=[json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        self.assertTrue(any(not event["allowed"] for event in events))
        self.assertTrue(any(event["allowed"] for event in events))

    def test_fresh_directory_never_overwrites_existing(self):
        target = self.root/"existing"
        target.mkdir()
        marker = target/"keep.txt"
        marker.write_text("keep",encoding="utf-8")
        with self.assertRaises(FileExistsError):
            TOOL.fresh_directory(target,self.root)
        self.assertEqual(marker.read_text(encoding="utf-8"),"keep")

    def test_reparse_ancestor_is_rejected(self):
        original = Path.lstat
        def altered(path,*args,**kwargs):
            info = original(path,*args,**kwargs)
            return SimpleNamespace(st_mode=info.st_mode,st_file_attributes=0x400) if path==self.root else info
        with patch.object(Path,"lstat",altered):
            with self.assertRaises(ValueError):
                TOOL.checked_path(self.root/"new",under=self.root,exists=False)

    def test_locked_requirements_multiline_hashes(self):
        target = self.root/"lock.txt"
        target.write_text("--only-binary=:all:\n\nname_one==1.2.3 \\\n --hash=sha256:"+"a"*64+" \\\n --hash=sha256:"+"b"*64+"\n",encoding="utf-8")
        self.assertEqual(TOOL.locked_requirements(target),{"name-one":{"version":"1.2.3","hashes":["a"*64,"b"*64]}})






    def test_metadata_body_examples_never_override_headers(self):
        data = b"Metadata-Version: 2.1\nName: distro\nVersion: 1.9.0\n\nExample\nName: Other OS\nVersion: 2015\n"
        self.assertEqual(TOOL.metadata_fields(data),{"Name":"distro","Version":"1.9.0"})

    def test_metrics_do_not_confuse_empty_and_success(self):
        truth = [{"token":"UMI0001","text":"UMI0001 ABC","bbox":[10,10,100,30],"edge":True}]
        full = {"code":100,"data":[{"text":"UMI0001 ABC","polygon":[[10,10],[100,10],[100,30],[10,30]],"score":None}]}
        metrics = TOOL.result_metrics(full,truth,[200,100])
        self.assertTrue(metrics["passed"])
        self.assertEqual(metrics["identifierHits"],1)
        self.assertEqual(metrics["matchedIdentifiersWithOverlappingCoordinates"],1)
        empty = TOOL.result_metrics({"code":101,"data":[]},truth,[200,100])
        self.assertFalse(empty["passed"])
        self.assertEqual(empty["missingEdgeIdentifiers"],["UMI0001"])

    def test_source_retention_never_targets_main_root_version(self):
        audit = load("vl_source_layout_test",Path(TOOL.__file__).with_name("audit_vl_candidate.py"))
        source = self.root/"source"
        (source/"tools").mkdir(parents=True)
        (source/"VERSION").write_text("3.1.0",encoding="utf-8")
        (source/"tools"/"bundle.py").write_text("# fixture",encoding="utf-8")
        plan = audit.source_retention_plan(source)
        prefix = "LICENSES/plugins/win32_PaddleOCRVL_1_6/source-records/"
        self.assertEqual(len(plan),2)
        self.assertTrue(all(item["destinationRelative"].startswith(prefix) for item in plan))
        self.assertIn(prefix+"VERSION",[item["destinationRelative"] for item in plan])
        self.assertNotIn("VERSION",[item["destinationRelative"] for item in plan])

    def test_fabricated_spotting_confidence_does_not_pass(self):
        truth = [{"token":"ONE","text":"ONE","bbox":[0,0,10,10],"edge":True}]
        result = {"code":100,"data":[{"text":"ONE","polygon":[[0,0],[10,0],[10,10],[0,10]],"score":0.99}]}
        metrics = TOOL.result_metrics(result,truth,[100,100])
        self.assertFalse(metrics["scoreNullContract"])
        self.assertFalse(metrics["passed"])

    def test_wrong_but_in_bounds_coordinates_do_not_pass(self):
        truth = [{"token":"ONE","text":"ONE","bbox":[0,0,10,10],"edge":True}]
        result = {"code":100,"data":[{"text":"ONE","polygon":[[50,50],[60,50],[60,60],[50,60]]}]}
        metrics = TOOL.result_metrics(result,truth,[100,100])
        self.assertTrue(metrics["coordinatesBounded"])
        self.assertEqual(metrics["matchedIdentifiersWithOverlappingCoordinates"],0)
        self.assertFalse(metrics["passed"])

    def test_partial_or_truncation_never_passes_as_complete(self):
        truth = [{"token":"ONE","text":"ONE","bbox":[0,0,10,10],"edge":True}]
        base = {"code":100,"data":[{"text":"ONE","polygon":[[0,0],[10,0],[10,10],[0,10]]}]}
        partial = {**base,"partial":True}
        self.assertFalse(TOOL.result_metrics(partial,truth,[100,100])["passed"])
        truncated = {**base,"metadata":{"textRecognition":{"tiles":[{"generation":[{"finishReason":"length"}]}]}}}
        result = TOOL.result_metrics(truncated,truth,[100,100])
        self.assertTrue(result["truncationDetected"])
        self.assertFalse(result["passed"])

    def test_document_progress_requires_actual_selected_page_result(self):
        event = {"page":2,"completedPages":1,"totalPages":1,"failed":False,"result":{"code":100,"data":{}}}
        self.assertTrue(TOOL.document_progress_complete([event],[2]))
        self.assertFalse(TOOL.document_progress_complete([],[2]))
        self.assertFalse(TOOL.document_progress_complete([{**event,"page":1}],[2]))
        self.assertFalse(TOOL.document_progress_complete([{**event,"completedPages":0}],[2]))
        self.assertFalse(TOOL.document_progress_complete([{**event,"totalPages":3}],[2]))
        self.assertFalse(TOOL.document_progress_complete([{**event,"failed":True}],[2]))
        self.assertFalse(TOOL.document_progress_complete([{**event,"result":None}],[2]))

    def test_original_page_numbers_are_checked(self):
        source = {"code":100,"data":{"pages":[{"page":1}],"blocks":[]}}
        self.assertFalse(TOOL.result_metrics(source,[],[100,100],[2])["selectedPagesCorrect"])

    def test_process_tree_excludes_unrelated_processes(self):
        self.assertEqual(PROBE.descendants({2:1,3:2,4:99,5:4,6:1},1),{1,2,3,6})

    def test_write_json_preserves_prior_evidence(self):
        path = self.root/"evidence.json"
        TOOL.write_json(path,{"first":True})
        with self.assertRaises(FileExistsError):
            TOOL.write_json(path,{"second":True})
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")),{"first":True})


def load(name,path):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tools",type=Path,required=True)
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--report",type=Path)
    args = parser.parse_args()
    WORK = args.work
    TOOL = load("vl_acceptance_tools_test",args.tools/"vl_candidate_acceptance.py")
    PROBE = load("vl_resource_tools_test",args.tools/"vl_resource_probe.py")
    completed = unittest.main(argv=[sys.argv[0]],verbosity=2,exit=False)
    if args.report:
        from datetime import datetime, timezone
        TOOL.write_json(args.report,{"timestamp":datetime.now(timezone.utc).isoformat(),"testsRun":completed.result.testsRun,
            "failures":len(completed.result.failures),"errors":len(completed.result.errors),"successful":completed.result.wasSuccessful(),
            "gpuInferenceStarted":False,"formalBuildStarted":False,
            "sha256":{str(path):TOOL.sha256(path) for path in (args.tools/"vl_candidate_acceptance.py",args.tools/"vl_resource_probe.py",Path(__file__))}})
    sys.exit(0 if completed.result.wasSuccessful() else 1)
