def feature_store_lookup(feature_store, requests, defaults):
    combined_requests = []
    for request in requests:
        offline = feature_store.get(request["user_id"], defaults)
        combined_requests.append({**offline, **request["online_features"]})
    return combined_requests