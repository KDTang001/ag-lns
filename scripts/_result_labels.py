"""Read archived result labels without rewriting the original experimental records."""
import json


def load_results(stream):
    return json.loads(stream.read().replace("Frozen DyNA-LNS (UU)", "AG-LNS (UU)")
                      .replace("DyNA-LNS", "AG-LNS"))
