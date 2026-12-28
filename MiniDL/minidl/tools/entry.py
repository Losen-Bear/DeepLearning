"""Named example dispatch."""


def run_example(name, examples):
    if name not in examples:
        raise ValueError(f"Unknown example: {name}")
    return examples[name]()
