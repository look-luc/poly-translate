import configparser
import os
from pathlib import Path


def interpret_cfg_file(
    path_to_cfg: Path
) -> dict[str, dict[str, str]]:
    config_path = Path(path_to_cfg)

    parser = configparser.ConfigParser(interpolation=None)

    read_files = parser.read(config_path, encoding="utf-8")
    if not read_files:
        raise FileNotFoundError(f"Missing config file: {config_path}")

    return {section: dict(parser[section]) for section in parser.sections()}
