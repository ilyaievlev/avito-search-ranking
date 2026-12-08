import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen, urlretrieve

DATA_URL = "https://disk.yandex.ru/d/j5Z5loitHyjUjg"
YADISK_API = "https://cloud-api.yandex.net/v1/disk/public/resources/download"
FILES = ["train.csv.gz", "test.csv.gz"]


def download_data(data_dir, files=FILES, public_url=DATA_URL):
    """Скачивает файлы с публичной папки Яндекс Диска, если их ещё нет в data_dir."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in files:
        path = data_dir / name
        if path.exists():
            continue
        query = urlencode({"public_key": public_url, "path": f"/{name}"})
        with urlopen(f"{YADISK_API}?{query}") as resp:
            href = json.load(resp)["href"]
        tmp = path.with_suffix(path.suffix + ".part")  # недокачанный файл не примем за готовый
        urlretrieve(href, tmp)
        tmp.rename(path)
        print(f"скачан {name}: {path.stat().st_size / 2**20:.0f} МБ")
