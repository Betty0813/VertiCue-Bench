"""Adapters execute the repository's existing functions/AST, without changing them."""
from __future__ import annotations

import ast
import copy
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from common import sha256


def assignment_name(node):
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return node.target.id
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
        return node.targets[0].id
    return None


class OriginalRules:
    def __init__(self, repo, config):
        self.repo, self.config = Path(repo), config
        self.path = self.repo / "scripts/gt_l5_build.py"
        sys.path.insert(0, str(self.path.parent))
        name = "semantic_audit_original_l5"
        spec = importlib.util.spec_from_file_location(name, self.path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        self.module = module
        self.tree = ast.parse(self.path.read_text(encoding="utf-8"))
        self.functions = {n.name: n for n in self.tree.body if isinstance(n, ast.FunctionDef)}
        self.extracted = []
        self.mean_configs = {}
        for task, name in [("L5-1", "build_l5_1"), ("L5-2", "build_l5_2")]:
            node = self.functions[name]
            mean = next(n for n in node.body if assignment_name(n) == "mean_cfg")
            self.mean_configs[task] = ast.literal_eval(mean.value)
        self._compile_cmd()
        self._compile_sgf()
        self._compile_osp()
        self._compile_reference_overrides()

    def _compile_reference_overrides(self):
        # Replace only the mask assignment; all original denominators, quality checks,
        # height aggregation and threshold-loop aggregation remain executable source.
        for source_name, output_name, target, domain in [
            ("compute_mean_h_for_land_cover", "mean_with_reference", "M", "M_valid"),
            ("water_frac_in_circle", "water_with_reference", "w", "m_in")]:
            node = copy.deepcopy(self.functions[source_name])
            node.name = "_" + output_name
            node.args.args.append(ast.arg(arg="_reference_mask"))

            class ReplaceMask(ast.NodeTransformer):
                def visit_Assign(self, statement):
                    if assignment_name(statement) == target:
                        statement.value = ast.parse("_reference_mask & " + domain, mode="eval").body
                    return self.generic_visit(statement)

            node = ReplaceMask().visit(node)
            namespace = dict(self.module.__dict__)
            exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
                         str(self.path), "exec"), namespace)
            setattr(self, output_name, namespace[node.name])

    def _compile(self, name, arguments, body, returned, extra=None):
        namespace = dict(self.module.__dict__)
        namespace.update(extra or {})
        returned_node = ast.parse("return " + returned).body[0]
        f = ast.FunctionDef(name=name, args=ast.arguments(posonlyargs=[], args=[ast.arg(arg=a)
                            for a in arguments], kwonlyargs=[], kw_defaults=[], defaults=[]),
                            body=copy.deepcopy(body) + [returned_node], decorator_list=[])
        tree = ast.fix_missing_locations(ast.Module(body=[f], type_ignores=[]))
        exec(compile(tree, str(self.path), "exec"), namespace)
        for node in body:
            if node.lineno >= 100:  # Synthetic argument scaffolding has no source-file location.
                self.extracted.append({"adapter": name, "source": str(self.path),
                                       "start_line": node.lineno, "end_line": node.end_lineno})
        return namespace[name]

    def _compile_cmd(self):
        cfg = self.config["L5_3"]
        namespace = dict(self.module.__dict__)
        namespace.update(cfg= self.config, T_range=cfg["T_range"], K_T=int(cfg["K_T"]),
                         P_HIGH=float(cfg["P_HIGH"]), P_LOW=float(cfg["P_LOW"]))
        nodes = [n for n in self.functions["build_l5_2"].body
                 if isinstance(n, ast.FunctionDef) and n.name in ("geo_score", "classify")]
        if len(nodes) != 2:
            raise RuntimeError("Original CMD functions changed; update the adapter explicitly")
        tree = ast.fix_missing_locations(ast.Module(body=copy.deepcopy(nodes), type_ignores=[]))
        exec(compile(tree, str(self.path), "exec"), namespace)
        self.cmd_classify = lambda lc, mean: namespace["classify"](
            SimpleNamespace(land_cover_name=lc), mean)
        self.cmd_geo_score = namespace["geo_score"]
        self.extracted.extend({"adapter": "CMD", "source": str(self.path), "start_line": n.lineno,
                               "end_line": n.end_lineno} for n in nodes)

    def _trial(self, name):
        return next(n for n in self.functions[name].body if isinstance(n, ast.For)
                    and isinstance(n.target, ast.Name) and n.target.id == "trial")

    def _compile_sgf(self):
        trial = self._trial("build_l5_1")
        loop = next(n for n in trial.body if isinstance(n, ast.For)
                    and any(assignment_name(x) == "cond_sem" for x in n.body))
        start = next(i for i, n in enumerate(loop.body) if assignment_name(n) == "Tr")
        stop = next(i for i, n in enumerate(loop.body)
                    if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Subscript)
                    and isinstance(n.targets[0].value, ast.Name) and n.targets[0].value.id == "ok_flags")
        self.sgf_option = self._compile("_sgf_option", ["lc", "mean_h", "x", "T_range"],
            ast.parse("sem_flags = {}; geo_flags = {}; ok_flags = {}; k = 'candidate'").body
            + loop.body[start:stop + 1],
            "{'cond_sem': cond_sem, 'cond_geo': cond_geo, 'ok': ok_flags[k]}")

    def _compile_osp(self):
        body = self._trial("build_l5_3").body
        valid = next(n for n in body if assignment_name(n) == "M_valid")
        index = next(i for i, n in enumerate(body) if assignment_name(n) == "metrics")
        metrics_nodes = [valid, body[index], body[index + 1]]
        if not isinstance(metrics_nodes[-1], ast.For):
            raise RuntimeError("Original OSP feature block changed")
        self.osp_features = self._compile("_osp_features",
            ["chm_m", "valid", "centers", "r_in", "R_set", "T_open", "T_shelter", "wfrac"],
            metrics_nodes, "metrics")
        selected = []
        start = next(i for i, n in enumerate(body) if assignment_name(n) == "invalid")
        for n in body[start:]:
            name = assignment_name(n)
            if name in {"invalid", "n_in_mean", "n_in_std", "n_in_frac", "n_ring_mean", "n_ring_frac",
                        "camp_score", "best", "sorted_scores", "margin"}:
                selected.append(n)
            elif isinstance(n, ast.FunctionDef) and n.name == "norm_feature":
                selected.append(n)
            elif isinstance(n, ast.For) and any(isinstance(x, ast.Assign)
                 and isinstance(x.targets[0], ast.Subscript)
                 and isinstance(x.targets[0].value, ast.Name)
                 and x.targets[0].value.id == "camp_score" for x in ast.walk(n)):
                selected.append(n)
        self.osp_score = self._compile("_osp_score", ["metrics", "P_water_hard"], selected,
            "{'scores': camp_score, 'invalid': invalid, 'best': best, 'margin': margin}")

    @staticmethod
    def capture(function, *args):
        captured = {}
        previous = sys.gettrace()

        def trace(frame, event, arg):
            if frame.f_code is function.__code__:
                if event == "return":
                    captured.update(frame.f_locals)
                return trace
            return None

        sys.settrace(trace)
        try:
            result = function(*args)
        finally:
            sys.settrace(previous)
        return result, captured

    def mean_and_mask(self, arrays, lc, task):
        value, local = self.capture(self.module.compute_mean_h_for_land_cover,
            arrays["chm"], arrays["rgb"], arrays["nir"], arrays["g"], arrays["valid"],
            lc, self.mean_configs[task])
        if "M" not in local:
            raise ValueError("Original function did not construct a class mask")
        return value, local["M"], local["M_valid"]

    def water_and_masks(self, arrays, center, radius):
        water = self.config["L5_4"]["water"]
        arguments = [arrays["rgb"], arrays["nir"], arrays["g"], arrays["valid"],
                     tuple(center), int(radius)]
        fraction = self.module.water_frac_in_circle(*arguments, water["T_ndwi"], water["t_nir"])
        masks = []
        domain = None
        for threshold in water["T_ndwi"]:
            _, local = self.capture(self.module.water_frac_in_circle,
                                   *arguments, [threshold], water["t_nir"])
            if "w" not in local:
                raise ValueError("Original water function did not construct a mask")
            domain = local["m_in"]
            masks.append({"threshold": threshold, "mask": local["w"]})
        return fraction, masks, domain

    def osp_geometry(self, arrays, roi, fractions):
        cfg = self.config["L5_4"]
        radii = np.linspace(roi["r_out_range"][0], roi["r_out_range"][1], cfg["K_R"]).astype(int).tolist()
        return self.osp_features(arrays["chm"], arrays["valid"], roi["centers_rc"],
             roi["r_in"], radii, cfg["T_open"], cfg["T_shelter"], fractions)

    def decode_osp_roi(self, saved_roi):
        # gt_l5_build.py writes [v[1], v[0]] under the misleading key centers_rc.
        # Validate that exact source expression before applying its inverse.
        node = next((n for n in ast.walk(self.functions["build_l5_3"])
                     if isinstance(n, ast.Dict) and any(isinstance(k, ast.Constant)
                     and k.value == "centers_rc" for k in n.keys)), None)
        if node is None:
            raise RuntimeError("Cannot identify original OSP coordinate serialization")
        expression = next(value for key, value in zip(node.keys, node.values)
                          if isinstance(key, ast.Constant) and key.value == "centers_rc")
        if not isinstance(expression, ast.DictComp) or not isinstance(expression.value, ast.List):
            raise RuntimeError("OSP coordinate serialization changed")
        order = []
        for value in expression.value.elts:
            subscript = value.args[0] if isinstance(value, ast.Call) else value
            order.append(ast.literal_eval(subscript.slice))
        if order != [1, 0]:
            raise RuntimeError("OSP coordinate serialization requires a new explicit adapter")
        return {**saved_roi, "centers_rc": {key: [int(value[1]), int(value[0])]
                                             for key, value in saved_roi["centers_rc"].items()}}

    def decide(self, question, candidates):
        task, evidence = question["task"], question["gt_record"]["evidence_gt"]
        if task == "L5-1":
            target = evidence["target"]["x"]
            # Use the exact interval saved with this item, with unchanged endpoints.
            limits = evidence["target"]["T_range_m"]
            ranges = {target: {"T_low": limits[0], "T_high": limits[1]}}
            per = {}
            for key, c in candidates.items():
                if c.get("mean_h_m") is None:
                    per[key] = {"cond_sem": c["land_cover"] == target,
                                "cond_geo": None, "ok": False}
                else:
                    per[key] = self.sgf_option(c["land_cover"], c["mean_h_m"], target, ranges)
            winners = [k for k, v in per.items() if v["ok"]]
            return {"gt": winners[0] if len(winners) == 1 else None,
                    "unique": len(winners) == 1, "valid_options": winners, "per_option": per}
        if task == "L5-2":
            per = {k: (self.cmd_classify(c["land_cover"], c["mean_h_m"])
                      if c.get("mean_h_m") is not None else None) for k, c in candidates.items()}
            winners = [k for k, v in per.items() if v and v["type"] == evidence["target"]]
            return {"gt": winners[0] if len(winners) == 1 else None,
                    "unique": len(winners) == 1, "valid_options": winners, "per_option": per}
        cfg = self.config["L5_4"]
        metrics = {k: c["metrics"] for k, c in candidates.items()}
        scored = self.osp_score(metrics, cfg["water"]["P_water_hard"])
        best = scored["best"]
        valid = [k for k, invalid in scored["invalid"].items() if not invalid]
        unique = bool(valid and scored["margin"] >= cfg["stability"]["delta_score"]
                      and metrics[best]["water_frac_in"] <= cfg["water"]["P_water_ok"])
        return {**scored, "gt": best if unique else None, "unique": unique,
                "valid_options": valid,
                "water_trap_present": max(m["water_frac_in"] for m in metrics.values())
                                      >= cfg["water"]["P_water_trap"]}

    def provenance(self):
        return {"source": str(self.path), "sha256": sha256(self.path),
                "mean_configs": self.mean_configs, "ast_blocks": self.extracted,
                "mask_extraction": "Unmodified original function call; return-frame locals captured by sys.settrace",
                "decision_adapter": "Original AST blocks executed with explicit arguments; no threshold perturbation",
                "osp_coordinates": "Original writer stores [col,row] under centers_rc. Reader explicitly reverses this serialization; original GT/QA remain unchanged."}
