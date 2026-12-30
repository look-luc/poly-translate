import argparse
from pathlib import Path

from src.config.interpret_conf import interpret_cfg_file
from src.poly_translate.main import main

parser = argparse.ArgumentParser(description="Train and/or evaluate models")
if __name__ == "__main__":
    parser.add_argument("--train", action="store_true", default=False, help="Train models")
    parser.add_argument("--eval", action="store_true", default=False, help="Run evaluation")
    parser.add_argument(
        "config",
        nargs="?",
        type=Path,
        default=Path("configs/unification.cfg"),
        help="Path to the config file",
    )

    args = parser.parse_args()
    cfg = interpret_cfg_file(args.config)["config"]

    main(
        train=args.train,
        eval_after=args.eval,
        batch_size=int(cfg["batch_size"]),
        grad_accum_steps=int(cfg["grad_accum_steps"]),
        epochs=int(cfg["epochs"]),
        lr=float(cfg["lr"]),
        max_batches_per_split=int(cfg["max_batches_per_split"]),
        max_gen_batches_per_split=int(cfg["max_gen_batches_per_split"]),
        max_new_tokens=int(cfg["max_new_tokens"]),
        eval_ratio_size=float(cfg["eval_ratio_size"]),
        num_workers=int(cfg.get("max_workers", cfg.get("num_workers", 0))),
    )
    print("ran")
