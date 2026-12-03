"""Reanalyze archived measurements to a NEW directory, with no cloud/API calls."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .cloud_analysis import analyze_cloud
from .cloud_results import write_cloud_results
from .cloud_session import write_json


def replay(source: Path, output: Path) -> dict:
    source, output = source.resolve(), output.resolve()
    if output == source or output in source.parents or source in output.parents:
        raise ValueError("离线报告必须放在原实验目录之外，防止改写历史证据")
    request = json.loads((source / "request.json").read_text())
    acquisition = json.loads((source / "acquisition.json").read_text())
    if acquisition.get("status") != "acquired":
        raise ValueError("仅支持完整采集记录，不能把部分数据重放成完整实验")
    records = acquisition["records"]
    arrays = []
    for record in records:
        index = record["index"]
        if type(index) is not int or index < 0:
            raise ValueError("非法采点编号")
        path = source / "points" / f"{index:05d}" / "raw.npz"
        expected = record.get("raw_sha256")
        if expected and hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("原始数据摘要不一致，停止重放")
        with np.load(path, allow_pickle=False) as archive:
            arrays.append(archive["iq"])
    analysis = analyze_cloud(request["tool"], records, arrays, request["parameters"])
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "analysis.json", analysis)
    write_json(output / "provenance.json", {"source_experiment": str(source),
               "analysis_version": analysis["analysis_version"], "new_measurements": 0,
               "historical_labels_changed": False, "purpose": "offline analysis, not a new training answer"})
    write_cloud_results(output, request["tool"], records, arrays)
    return analysis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = replay(args.source, args.output)
    print(json.dumps(result["judgment"], ensure_ascii=False, indent=2))
    print("离线报告：", args.output)


if __name__ == "__main__":
    main()
