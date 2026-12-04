"""Parse command-line settings for stationwatch experiments."""

import argparse
from dataclasses import fields

from stationwatch.config import Config, load_config


def parse_config(argv=None):
    """Parse CLI options and load the effective configuration."""
    parser = argparse.ArgumentParser(
        description="Load stationwatch settings.", allow_abbrev=False
    )
    parser.add_argument("--config", help="Path to the YAML settings file")
    for field in fields(Config):
        flag = "--" + field.name.replace("_", "-")
        parser.add_argument(flag, type=field.type, default=argparse.SUPPRESS)

    overrides = vars(parser.parse_args(argv))
    yaml_path = overrides.pop("config")
    try:
        return load_config(yaml_path, overrides)
    except ValueError as error:
        parser.error(str(error))
