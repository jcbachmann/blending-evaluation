#!/usr/bin/env python

import argparse
import logging
import os
from typing import TYPE_CHECKING

from bmh.benchmark.data import BenchmarkData
from bmh.helpers.identifiers import get_identifier
from data_explorer import app

from benchmark_explorer.simulator_benchmark_explorer import testlets
from benchmark_explorer.simulator_benchmark_explorer.evaluation import Evaluation

if TYPE_CHECKING:
    from data_explorer.testlet import Testlet


def read_evaluation(evaluation_path: str) -> Evaluation:
    evaluation = Evaluation(get_identifier(evaluation_path), evaluation_path)
    evaluation.references = BenchmarkData().read_references(evaluation_path)
    return evaluation


def main(args):
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s [%(module)s]: %(message)s",
    )

    standard = read_evaluation(args.standard)
    assert standard.references is not None
    evaluations = [read_evaluation(s) for s in args.evaluations]

    static_testlets: list[Testlet] = [
        testlets.MaterialIdentifierTestlet(),
        testlets.DepositionIdentifierTestlet(),
    ]

    dynamic_testlets: list[Testlet] = [testlets.CorrelationTestlet(e) for e in evaluations]

    app.execute(
        path=os.path.abspath(args.path),
        entry_list=[s for _, s in standard.references.items()],
        testlet_list=static_testlets + dynamic_testlets,
        label="Benchmark Explorer",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark Explorer")

    parser.add_argument("--path", default=".", type=str, help="output path for images")
    parser.add_argument("-v", "--verbose", default=False, action="store_true", help="enables verbose logging")
    parser.add_argument("--standard", default="./standard", type=str, help="standard which all other results are compared to")
    parser.add_argument("evaluations", type=str, nargs="+", help="paths to evaluations which are compared against standard")

    main(parser.parse_args())
