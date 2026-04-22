

from pathlib import Path
import sys
from datetime import datetime, date, timedelta

script_dir = Path(__file__).parent
project_dir = Path(__file__).parent.parent
data_dir = Path('phase_2/data/ohlcv/BTC-USDT')
config_file = project_dir / "configs" / "dev.yaml"
p = Path("../configs/dev.yaml")
l = ("data", "ohlcv", "BTC-USDT")
c = Path('phase_2/configs/dev.yaml')
print(config_file.is_file())
print(config_file.exists())
print(project_dir.is_dir())
print(config_file.name)
print(config_file.stem)
print(config_file.suffix)
print(config_file.parent)
print(config_file.absolute())

print(script_dir)
print(project_dir)
print(data_dir)
print(config_file)
print(p)
print(c)
