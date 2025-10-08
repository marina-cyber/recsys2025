import numpy as np

 
def hit_rate(recommended_list, bought_list):
    '''
    Hit rate = (был ли хотя бы 1 релевантный товар среди рекомендованных)  
    '''
    
    bought_list = np.array(bought_list)
    reco_list = np.array(recommended_list)
    
    flags = np.isin(bought_list, reco_list)
    
    hit_rate = (flags.sum() > 0) * 1
    
    return hit_rate


def hit_rate_at_k(recommended_list, bought_list, k=5):
    '''
    Hit rate@k = (был ли хотя бы 1 релевантный товар среди топ-k рекомендованных)
    '''
    
    bought_list = np.array(bought_list)
    reco_list = np.array(recommended_list[0:k])

    flags = np.isin(bought_list, reco_list)
    
    hit_rate = (flags.sum() > 0) * 1
    
    return hit_rate


def precision(recommended_list, bought_list):
    '''
    Precision= (# of recommended items that are relevant) / (# of recommended items) 
    '''
    
    bought_list = np.array(bought_list)
    reco_list = np.array(recommended_list)
    
    flags = np.isin(bought_list, reco_list)
    
    precision = flags.sum() / len(reco_list)
    
    return precision


def precision_at_k(recommended_list, bought_list, k=5):
    '''
    Precision@k = (# of recommended items @k that are relevant) / (# of recommended items @k)
    '''
    
    bought_list = np.array(bought_list)
    reco_list = np.array(recommended_list[0:k])

    
    #assert len(bought_list) > len(recommended_list)     
    
    flags = np.isin(bought_list, reco_list)
    
    precision = flags.sum() / len(reco_list)
    
    
    return precision


def money_precision_at_k(recommended_list, bought_list, prices_recommended, k=5):
    '''
    Money Precision@k = (сумма цен релевантных рекомендованных товаров @k) / (сумма цен всех рекомендованных товаров @k)'''
        
    bought_list = np.array(bought_list)
    reco_list = np.array(recommended_list[0:k])
    prices_reco = np.array(prices_recommended[0:k])
    
    flags = np.isin(reco_list, bought_list)
    
    precision = sum(flags*prices_reco)/sum(prices_reco)
     
    return precision


def recall(recommended_list, bought_list):
    '''
    Recall = (# of recommended items that are relevant) / (# of relevant items)
    '''
    
    bought_list = np.array(bought_list)
    reco_list = np.array(recommended_list)
    
    flags = np.isin(bought_list, reco_list)
    
    recall = flags.sum() / len(bought_list)
    
    return recall


def recall_at_k(recommended_list, bought_list, k=5):
    '''
    Recall@k = (# of recommended items @k that are relevant) / (# of relevant
    '''
    
    
    bought_list = np.array(bought_list)
    reco_list = np.array(recommended_list[0:k])
    
    flags = np.isin(bought_list, reco_list)
    
    recall = flags.sum() / len(bought_list)
    
    return recall



def money_recall_at_k(recommended_list, bought_list, prices_recommended, prices_bought, k=5):
    '''
    Money Recall@k = (сумма цен релевантных рекомендованных товаров @k) / (сумма цен всех купленных товаров)
    '''
    
    bought_list = np.array(bought_list)
    reco_list = np.array(recommended_list[0:k])
    prices_reco = np.array(prices_recommended[0:k])
    prices_bought = np.array(prices_bought)

    flags = np.isin(reco_list, bought_list)
 
    precision = sum(flags*prices_reco)/sum(prices_bought)
    
    return precision


def ap_k(recommended_list, bought_list, k=5):
    '''
    Average Precision@k = среднее значение precision@i для всех i, для которых рекомендованный товар на i-ой позиции релевантен
    '''
    
    bought_list = np.array(bought_list)
    reco_list = np.array(recommended_list)
    
    flags = np.isin(recommended_list, bought_list)
    
    r = sum(flags)

    if r == 0:
        return 0
    
    sum_ = 0
    for i in range(0, k-1):
        if flags[i] :
            p_k = precision_at_k(recommended_list, bought_list, k=i+1)
            sum_ += p_k
            
    result = sum_ / r
    
    return result