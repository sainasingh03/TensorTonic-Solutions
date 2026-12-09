def item_cf_predict(user_ratings: list, item_similarities: list, target: int) -> float:
    """
    Returns the similarity-weighted rating prediction.
    """
    
    assert len(user_ratings) == len(item_similarities)
    
    nominator = 0
    denominator = 0
    
    for i in range(len(user_ratings)):
        if i == target:
            continue 
        if user_ratings[i] == 0:
            continue
        if item_similarities[i]<=0:
            continue
        else:
            nominator += user_ratings[i]*item_similarities[i]
            denominator += item_similarities[i]

    if denominator == 0:
        return 0.0
    predicted_rating = nominator/denominator
    return predicted_rating
            