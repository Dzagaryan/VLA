from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"


def results_for(directory):
    return RESULTS / Path(directory).resolve().name


def dataset_index_dir(data):
    if (data / "train.jsonl").is_file() or (data / "test.jsonl").is_file():
        return data
    return results_for(data)


def image_root(data):
    if data.resolve().parent == RESULTS:
        return PROJECT / "data" / data.name
    return data


def report_file(run, filename):
    path = results_for(run) / filename
    return path if path.is_file() else run / filename


def plot_path(run, filename):
    folder = results_for(run) / "plots"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / filename
