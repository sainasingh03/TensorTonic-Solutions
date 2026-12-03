def deduplicate(records, key_columns, strategy):
    groups = {}
    key_order = []
    for record in records:
        key = tuple(record[column] for column in key_columns)
        if key not in groups:
            groups[key] = []
            key_order.append(key)
        groups[key].append(record)
    selected = []
    for key in key_order:
        group = groups[key]
        if strategy == "first":
            selected.append(group[0])
        elif strategy == "last":
            selected.append(group[-1])
        else:
            selected.append(min(group, key=lambda record: sum(value is None for value in record.values())))
    return selected