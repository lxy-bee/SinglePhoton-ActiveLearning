# -*- coding: utf-8 -*-
"""
Created on Mon Sep 13 18:07:52 2021

active strategy
coreset

@author: wenzt
"""

import torch
import numpy as np
import math
from sklearn.cluster import MiniBatchKMeans
import torch.nn.functional as F


def inconsistency_learnable_sampling( all_loader, model, classifier, num_budget):

    """
    使用 "inconsistency - entropy" 策略进行主动学习选取。
    适用于与 MultiPhotonNpzFolder(random_single=False) 等
    会一次返回 (images=[N,C,H,W], label, sample_idx) 的数据集，
    并用默认collate_fn组成 batch => [batch_size, N, C, H, W].

    Args:
        model (nn.Module): 用于预测的模型。需要输出 [B*N, num_classes] 的logits。
        all_loader (DataLoader): 其dataset的 __getitem__ 返回
                                  (images=[N,C,H,W], label=[N], sample_idx=[N])。
                                  batch_size = B => 组合 [B, N, C, H, W].
        num_budget (int): 需要选取的组数（得分最高的前 num_budget）。

    Returns:
        selected_indices (list[int]): 
            按得分从大到小选出的 num_budget 个组在 dataset 中的索引。
    """
    model.eval()
    classifier.eval()
    scores_and_indices = []

    # 遍历所有 batch
    for batch_data in all_loader:
        # batch_data 一般是 (images, label, sample_idx)
        images, _, sample_idx = batch_data
        # images => [B, N, C, H, W]
        # sample_idx => [B, N] (同一组里都是同样的 index)

        B, N, C, H, W = images.shape

        # Flatten到 [B*N, C, H, W] 送进模型
        images = images.view(B*N, C, H, W).cuda()

        with torch.no_grad():
            probs = classifier(model(images))  # => [B*N, num_classes]
            probs = F.softmax(probs, dim=1)  # => [B*N, num_classes]

        # 把 probs reshape 回 [B, N, num_classes]
        num_classes = probs.shape[1]
        probs = probs.view(B, N, num_classes)

        # 对 batch 内的每个组分别计算 score
        for i in range(B):
            group_probs = probs[i]  # => [N, num_classes]
            # group_probs += 1e-7 #avoid nan
            # group_probs[i] 就是第 i 个组对应的5张图(或者N张图)的概率分布

            # 取 dataset 索引。sample_idx[i] 形如 [N]，同组内都相同，一般取第0个即可
            group_dataset_index = sample_idx[i, 0].item()

            # 1) p_mean
            p_mean = group_probs.mean(dim=0)  # => [num_classes]

            # 2) entropy = - sum( p_mean(c) * log(p_mean(c)) )
            entropy = - (p_mean * p_mean.log()).sum().item()
            
            # *2) margin
            topprobs, _ = p_mean.topk(k=2, largest=True, sorted=True)
            margin = topprobs[0] - topprobs[1]

            # 3) inconsistency
            #   = mean(KL(p_i || p_mean))
            #   = mean over i=1..N of sum( p_i(c)*log(p_i(c)/p_mean(c)) )
            kl_mat = p_mean * (p_mean.log() - group_probs.log())  # => [N, num_classes]
            kl_vals = kl_mat.sum(dim=1)  # => [N]
            # inconsistency = kl_vals.mean().item()

            kl_vals = [i.item() for i in kl_vals]
            midx = np.argmax(kl_vals)
            del kl_vals[midx] 
            # midx = np.argmax(kl_vals)
            # del kl_vals[midx]
            inconsistency = np.mean(kl_vals)#.item()
            

            # 4) score = inconsistency - entropy
            score = inconsistency - margin#inconsistency - entropy#

            scores_and_indices.append((score, group_dataset_index))

    # 遍历完所有 batch 后，按照 score 从大到小排序
    scores_and_indices.sort(key=lambda x: x[0], reverse=True)

    # 选出 top num_budget
    selected_indices = [x[1] for x in scores_and_indices[:num_budget]]
    
    # uidx = np.array(uidx)
    # selected_indices = uidx[selected_indices]
    
    return selected_indices#.tolist()


def select_nearest_to_centroid( totfeas, uidx, n_clusters):

    # 1) 运行 k-means
    mbk = MiniBatchKMeans(n_clusters=n_clusters)
    mbk.fit(totfeas)
    labels = mbk.labels_  # [N], 每个样本被分配的聚簇标签
    cluster_centers = mbk.cluster_centers_  # [n_clusters, d]
    # kmeans = KMeans(n_clusters=n_clusters)
    # kmeans.fit(totfeas)
    # labels = kmeans.labels_               # shape=[N], 每个样本的簇编号
    # cluster_centers = kmeans.cluster_centers_  # shape=[n_clusters, d]

    selected_indices = []
    # 2) 对每个簇, 找到与中心距离最近的样本
    for cluster_id in range(n_clusters):
        # 找到该簇内所有样本在 features 中的下标
        cluster_mask = (labels == cluster_id)
        cluster_points_idx = np.where(cluster_mask)[0]

        if len(cluster_points_idx) == 0:
            # 可能出现某些簇没有任何样本的极端情况, 跳过或自行处理
            continue

        # 取出该簇所有特征
        cluster_feats = totfeas[cluster_points_idx]
        center = cluster_centers[cluster_id]

        # 计算它们与中心的距离(欧氏距离或平方距离)
        distances = np.sum((cluster_feats - center) ** 2, axis=1)
        # 找到最小距离对应的索引
        closest_idx_in_cluster = np.argmin(distances)
        # 对应到 features 的全局下标
        global_idx = cluster_points_idx[closest_idx_in_cluster]
        # 根据 global_idx 找到其在原数据集中的索引
        selected_indices.append(uidx[global_idx])

    return selected_indices

def cal_similarity_matrix(x, y):#labeled_embeddings:x ; unlabeled_embeddings: y
    
    yt = torch.transpose(y,1,0)
    x2 = torch.mul(x,x)
    y2 = torch.mul(y,y)
    xy = torch.mm(x,yt)
    
    onex = torch.ones(1,y.size(0))
    oney = torch.ones(x.size(0),1)
    
    x2s = torch.sum(x2,dim=1).unsqueeze(1)
    x22 = torch.mm(x2s,onex)
    
    y2s = torch.sum(y2,dim=1).unsqueeze(0)
    y22 = torch.mm(oney,y2s)
    
    dist = x22 + y22 - 2*xy
    
    return dist
    
def acquire_new_sample(budget, candnamelist, emb_lab, emb_un):#select diverse sampels based on embeddings
    
    selectedid = []
    new_sample = []
    
    emb_lab = [i.numpy() for i in emb_lab]
    emb_lab = np.array(emb_lab)
    emb_lab = torch.from_numpy(emb_lab)
    
    emb_un = [i.numpy() for i in emb_un]
    emb_un = np.array(emb_un)
    emb_un = torch.from_numpy(emb_un)
    
    v = cal_similarity_matrix(emb_lab, emb_un)
    for tsample in range(budget):
        v,_ = torch.min(v,dim=0)
        selectedid += [np.argmax((v.numpy()))]
        #print(np.max((v.numpy())))
        new_sample += [candnamelist[selectedid[-1]]]
        del candnamelist[selectedid[-1]]
        # similarity = torch.cat([similarity[:,:selectedid[-1]],similarity[:,selectedid[-1]+1:]],dim=1)
        emb_new = emb_un[selectedid[-1],:].unsqueeze(0)
        emb_un = torch.cat([ emb_un[:selectedid[-1],:], emb_un[selectedid[-1]+1:,:] ], dim=0)
        addsimrow = cal_similarity_matrix(emb_new, emb_un)
        v = torch.cat((v[:selectedid[-1]], v[(selectedid[-1]+1):]))
        v  = torch.cat([v.unsqueeze(0),addsimrow])
    
    return new_sample

# label_feas = f1m0[train_lbl_idx,:]
# unlabel_feas = f1m0[train_unlbl_idx,:]
# new_sample = acquire_new_sample(50, train_unlbl_idx, torch.from_numpy(label_feas), torch.from_numpy(unlabel_feas))
# label_feas = totfeas[coreset,:]
# uidx = list( set([i for i in range(50000)]) - set(coreset.tolist()) )
# unlabel_feas = totfeas[uidx,:]
# new_sample = acquire_new_sample(5000, uidx, torch.from_numpy(label_feas), torch.from_numpy(unlabel_feas))


### random selection
def random_select(budget, unlbl_idx):
    
    lbl_idx = np.random.randint(0,len(unlbl_idx) - 1, budget).tolist()
    
    return lbl_idx

def random_per_class(labels, budget, n_class):
    lbl_per_class = budget // n_class
    lbl_idx = []
    # unlbl_idx = []
    for i in range(n_class):
        idx = np.where(labels == i)[0]
        np.random.shuffle(idx)
        lbl_idx.extend(idx[:lbl_per_class])
        # unlbl_idx.extend(idx[lbl_per_class:])
    return lbl_idx#, unlbl_idx


def euclidean_distances(x, y, squared=True):
    """Compute pairwise (squared) Euclidean distances.
    """
    assert isinstance(x, np.ndarray) and x.ndim == 2
    assert isinstance(y, np.ndarray) and y.ndim == 2
    assert x.shape[1] == y.shape[1]

    x_square = np.sum(x*x, axis=1, keepdims=True)
    if x is y:
        y_square = x_square.T
    else:
        y_square = np.sum(y*y, axis=1, keepdims=True).T
    distances = np.dot(x, y.T)
    # use inplace operation to accelerate
    distances *= -2
    distances += x_square
    distances += y_square
    # result maybe less than 0 due to floating point rounding errors.
    np.maximum(distances, 0, distances)
    if x is y:
        # Ensure that distances between vectors and themselves are set to 0.0.
        # This may not be the case due to floating point rounding errors.
        distances.flat[::distances.shape[0] + 1] = 0.0
    if not squared:
        np.sqrt(distances, distances)
    return distances


###badge

def kmeans_plus(uidx, emb, num_budget):
    
    dist = euclidean_distances(emb, emb, squared=True)
    import time
    print('embedding dist calculated')
    
    uidx = np.array(uidx)
    candidx = [i for i in range(len(uidx))]
    
    newidx = [np.random.randint(0,len(candidx))]
    restidx = list( set(candidx) - set(newidx) )
    s0 = time.time()
    s = s0
    for i in range(num_budget - 1):
        tdist = dist[np.ix_(newidx,restidx)]
        tdist = tdist.min(axis=0)
        prob = ( tdist.T / tdist.sum() ).T
        newidx += np.random.choice(a=restidx, size=1, replace=False, p=prob).tolist()
        restidx = list( set(candidx) - set(newidx) )
        
        if i % int(num_budget/10) ==0:
            print('kmeans++ sampling ', i, time.time()-s)
            s = time.time()
    newidx = uidx[newidx]
    uidx = uidx.tolist()
    
    return newidx.tolist()

###badge for imagenet waiting for test
def kmeans_plus_partition(uidx, emb, num_budget, num_part):
    
    tuidx = uidx.copy()
    np.random.shuffle(tuidx)
    num_samples_group = int(len(uidx) / num_part)
    uidx_group = [tuidx[i*num_samples_group:(i+1)*num_samples_group] for i in range(num_part)]
    newidx = []
    for i in range(num_part):
        newidx += kmeans_plus(uidx_group[i], emb, int(num_budget / num_part))
    
    return newidx

### uncertainty min max softmax output
def uncertainty_sampling(totpre, uidx, num_budget):
    
    uidx = np.array(uidx)
    prob = totpre[uidx,:].max(axis=1)
    newidx = uidx[np.argsort(prob)[:num_budget]]
    
    return newidx.tolist()

### entropy
def entropy_sampling(totpre, uidx, num_budget):
    
    batchsize = 2048*5
    
    uidx = np.array(uidx)
    # totpre = totpre1[uidx,:]
    totpre = torch.from_numpy(totpre)
    numitr = math.ceil(len(totpre) / batchsize)
    
    entropy = []
    for i in range(numitr):
        prob = totpre[i*batchsize:(i+1)*batchsize,:].cuda()
        tentropy = - prob * torch.log(prob) 
        tentropy = tentropy.sum(dim=1)
        entropy += tentropy.cpu().numpy().tolist()

    newidx = uidx[np.argsort(entropy)[-num_budget:]]
    
    return newidx.tolist()

### confidence
def confidence_sampling_model(uidx, all_loader, classifier, model, num_budget, args):
    
    if classifier is not None:
        classifier.eval()
    if model is not None:
        model.eval()
        
    confidences = []
    for cur_iter, (inputs, labels, _) in enumerate(all_loader):
        if cur_iter % 10 == 1:
            print(cur_iter)
        inputs = inputs.type(torch.cuda.FloatTensor)
        inputs, labels = inputs.cuda(), labels.cuda(non_blocking=True)
        with torch.no_grad():
            if model is not None:
                preds = model(inputs)
                if classifier is not None:
                    preds = classifier(preds)
            else:
                preds = classifier(inputs)
            preds = F.softmax(preds, dim=1)
        
        topprobs,_ = preds.max(dim = 1)
        confidences += [topprobs.cpu()]
    
    confidences = torch.cat(confidences, dim=0)
    idx = torch.sort(confidences, descending=False).indices[:num_budget]
    uidx = np.array(uidx)

    if classifier is not None:
        classifier.train()
    if model is not None:
        model.train()
    
    if num_budget == 1:
        return [uidx[idx]]
    else:
        return uidx[idx].tolist()

###margin

def margin_sampling(totpre, uidx, num_budget):
    
    totpre = torch.from_numpy(totpre)
    
    topprobs, topprobs_idx = totpre.topk(dim=1, k=2, largest=True, sorted=True)
    batch_output_margins = topprobs[:, 0] - topprobs[:, 1]
    margins = batch_output_margins
    
    idx = torch.sort(margins, descending=False).indices[:num_budget]
    uidx = np.array(uidx)
    
    return uidx[idx].tolist()

def cal_margin(all_loader, classifier, model):
    
    if classifier is not None:
        classifier.eval()
    if model is not None:
        model.eval()
        
    margins = []
    for cur_iter, (inputs, labels, _) in enumerate(all_loader):
        if cur_iter % 10 == 1:
            print(cur_iter)
        inputs = inputs.type(torch.cuda.FloatTensor)
        inputs, labels = inputs.cuda(), labels.cuda(non_blocking=True)
        with torch.no_grad():
            if model is not None:
                preds = model(inputs)
                if classifier is not None:
                    preds = classifier(preds)
            else:
                preds = classifier(inputs)
            preds = F.softmax(preds, dim=1)
        
        topprobs, topprobs_idx = preds.topk(dim=1, k=2, largest=True, sorted=True)
        batch_output_margins = topprobs[:, 0] - topprobs[:, 1]
        margins += [batch_output_margins.cpu()]
    
    margins = torch.cat(margins, dim=0)

    if classifier is not None:
        classifier.train()
    if model is not None:
        model.train()
        
    return margins

def margin_sampling_model(uidx, all_loader, classifier, model, num_budget, args):
    
    if classifier is not None:
        classifier.eval()
    if model is not None:
        model.eval()
        
    margins = []
    for cur_iter, (inputs, labels, _) in enumerate(all_loader):
        if cur_iter % 10 == 1:
            print(cur_iter)
        if len(inputs.shape) == 5:
            B, N, C, H, W = inputs.shape
            inputs = inputs.view(B * N, C, H, W) 
            labels = labels.view(-1)
        inputs = inputs.type(torch.cuda.FloatTensor)
        inputs, labels = inputs.cuda(), labels.cuda(non_blocking=True)
        with torch.no_grad():
            if model is not None:
                preds = model(inputs)
                if classifier is not None:
                    preds = classifier(preds)
            else:
                preds = classifier(inputs)
            preds = F.softmax(preds, dim=1)
        
        topprobs, topprobs_idx = preds.topk(dim=1, k=2, largest=True, sorted=True)
        batch_output_margins = topprobs[:, 0] - topprobs[:, 1]
        margins += [batch_output_margins.cpu()]
    
    margins = torch.cat(margins, dim=0)
    idx = torch.sort(margins, descending=False).indices[:num_budget]
    uidx = np.array(uidx)

    if classifier is not None:
        classifier.train()
    if model is not None:
        model.train()
    
    if num_budget == 1:
        return [uidx[idx]]
    else:
        return uidx[idx].tolist()


