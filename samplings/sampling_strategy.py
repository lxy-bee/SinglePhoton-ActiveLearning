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


# def inconsistency_learnable_sampling(all_loader, model, classifier, num_budget):
#     """
#     使用 "inconsistency - entropy" 策略进行主动学习选取。
#     (已修改：Inconsistency 计算基于预测类别的计数逻辑)

#     规则 (针对 N=4):
#       - 4 个相同 (4): 0.0
#       - 3 个相同 (3,1): 0.25
#       - 2 个相同且另 2 个相同 (2,2): 0.5
#       - 2 个相同且另 2 个不同 (2,1,1): 0.75
#       - 4 个都不同 (1,1,1,1): 1.0
#     """
#     model.eval()
#     classifier.eval()
#     scores_and_indices = []

#     # 遍历所有 batch
#     for batch_data in all_loader:
#         images, _, sample_idx = batch_data
#         B, N, C, H, W = images.shape

#         # Flatten到 [B*N, C, H, W] 送进模型
#         images = images.view(B * N, C, H, W).cuda()

#         with torch.no_grad():
#             probs = classifier(model(images))
#             probs = F.softmax(probs, dim=1)

#         # 把 probs reshape 回 [B, N, num_classes]
#         num_classes = probs.shape[1]
#         probs = probs.view(B, N, num_classes)

#         # 对 batch 内的每个组分别计算 score
#         for i in range(B):
#             group_probs = probs[i]
#             group_dataset_index = sample_idx[i, 0].item()

#             # --- 1. 计算不一致性 (Inconsistency) ---
#             # 获取硬预测标签
#             group_preds = group_probs.argmax(dim=1)  # [N]

#             # 统计每个类别的数量
#             # unique_labels: 出现的类别, counts: 每个类别的计数
#             _, counts = torch.unique(group_preds, return_counts=True)
#             # 对计数进行降序排列，例如 [3, 1], [2, 2], [1, 1, 1, 1]
#             counts = torch.sort(counts, descending=True)[0]

#             # 根据计数分布计算 inconsistency (主要针对 N=4 设计)
#             if counts[0] == 4:
#                 # 模式: [4] -> 所有预测相同
#                 inconsistency = 0.0
#             elif counts[0] == 3:
#                 # 模式: [3, 1] -> 有一个不同
#                 inconsistency = 0.25
#             elif counts[0] == 2:
#                 # 可能是 [2, 2] 或 [2, 1, 1]
#                 if len(counts) > 1 and counts[1] == 2:
#                     # 模式: [2, 2] -> 两个不同 (两两分组)
#                     inconsistency = 0.5
#                 else:
#                     # 模式: [2, 1, 1] -> 三个不同 (两个一样，另外两个各不相同)
#                     inconsistency = 0.75
#             else:
#                 # 模式: [1, 1, 1, 1] -> 类别都不同 (或其他 N!=4 的离散情况)
#                 inconsistency = 1.0

#             # --- 2. 计算 Margin (基于平均概率分布) ---
#             p_mean = group_probs.mean(dim=0)
#             topprobs, _ = p_mean.topk(k=2, largest=True, sorted=True)
#             margin = topprobs[0] - topprobs[1]

#             # 4) score = inconsistency - entropy
#             score = inconsistency - margin  # inconsistency - entropy#

#             scores_and_indices.append((score, group_dataset_index))

#     # 遍历完所有 batch 后，按照 score 从大到小排序
#     scores_and_indices.sort(key=lambda x: x[0], reverse=True)

#     # 选出 top num_budget
#     selected_indices = [x[1] for x in scores_and_indices[:num_budget]]

#     # uidx = np.array(uidx)
#     # selected_indices = uidx[selected_indices]

#     return selected_indices  # .tolist()

def inconsistency_learnable_sampling(
    all_loader,
    model,
    classifier,
    num_budget,
    alpha=0.5,
    eps=1e-12
):
    """
    Normalized weighted inconsistency-margin sampling.

    For each candidate sample group S_i:
      d_i = condition inconsistency
      m_i = top-two predictive margin

    Normalize d_i and m_i within the current candidate pool:
      d_norm = (d_i - min(d)) / (max(d) - min(d) + eps)
      m_norm = (m_i - min(m)) / (max(m) - min(m) + eps)

    Since smaller margin means higher uncertainty:
      margin_uncertainty = 1 - m_norm

    Final score:
      score = alpha * d_norm + (1 - alpha) * margin_uncertainty
    """
    model.eval()
    classifier.eval()

    candidates = []

    for batch_data in all_loader:
        images, _, sample_idx = batch_data
        B, N, C, H, W = images.shape

        # [B, N, C, H, W] -> [B*N, C, H, W]
        images = images.view(B * N, C, H, W).cuda()

        with torch.no_grad():
            probs = classifier(model(images))
            probs = F.softmax(probs, dim=1)

        num_classes = probs.shape[1]
        probs = probs.view(B, N, num_classes)

        for i in range(B):
            group_probs = probs[i]
            group_dataset_index = sample_idx[i, 0].item()

#             # -------------------------------------------------
#             # 1. Compute condition inconsistency d_i
#             # -------------------------------------------------
#             group_preds = group_probs.argmax(dim=1)

#             _, counts = torch.unique(group_preds, return_counts=True)
#             counts = torch.sort(counts, descending=True)[0]

#             # Current rule for N=4:
#             # [4]       -> 0.00
#             # [3,1]     -> 0.25
#             # [2,2]     -> 0.50
#             # [2,1,1]   -> 0.75
#             # [1,1,1,1] -> 1.00
#             if counts[0] == 4:
#                 inconsistency = 0.0
#             elif counts[0] == 3:
#                 inconsistency = 0.25
#             elif counts[0] == 2:
#                 if len(counts) > 1 and counts[1] == 2:
#                     inconsistency = 0.5
#                 else:
#                     inconsistency = 0.75
#             else:
#                 inconsistency = 1.0
            
            # -------------------------------------------------
            # 1. Compute condition inconsistency d_i
            #    Use normalized prediction entropy.
            #    Works for any group size N.
            # -------------------------------------------------
            group_preds = group_probs.argmax(dim=1)

            counts = torch.bincount(
                group_preds,
                minlength=num_classes
            ).float()

            counts = counts[counts > 0]
            p = counts / counts.sum()

            entropy = -(p * torch.log(p + eps)).sum()

            # max entropy happens when predictions are uniformly distributed
            max_entropy = np.log(min(N, num_classes))

            inconsistency = (entropy / (max_entropy + eps)).item()
            # -------------------------------------------------
            # 2. Compute top-two margin m_i
            # -------------------------------------------------
            p_mean = group_probs.mean(dim=0)
            topprobs, _ = p_mean.topk(k=2, largest=True, sorted=True)
            margin = (topprobs[0] - topprobs[1]).item()

            candidates.append(
                {
                    "idx": group_dataset_index,
                    "inconsistency": float(inconsistency),
                    "margin": float(margin),
                }
            )

    if len(candidates) == 0:
        return []

    # -------------------------------------------------
    # 3. Normalize within the candidate pool
    # -------------------------------------------------
    inconsistencies = np.array(
        [item["inconsistency"] for item in candidates],
        dtype=np.float64
    )
    margins = np.array(
        [item["margin"] for item in candidates],
        dtype=np.float64
    )

    inconsistency_norm = (
        (inconsistencies - inconsistencies.min())
        / (inconsistencies.max() - inconsistencies.min() + eps)
    )

    margin_norm = (
        (margins - margins.min())
        / (margins.max() - margins.min() + eps)
    )

    # Smaller margin means higher uncertainty
    margin_uncertainty = 1.0 - margin_norm

    # -------------------------------------------------
    # 4. Normalized weighted UIS score
    # -------------------------------------------------
    scores = alpha * inconsistency_norm + (1.0 - alpha) * margin_uncertainty

    order = np.argsort(scores)[::-1]
    selected_indices = [candidates[i]["idx"] for i in order[:num_budget]]

    return selected_indices


def select_nearest_to_centroid(totfeas, uidx, n_clusters):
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


def cal_similarity_matrix(x, y):  # labeled_embeddings:x ; unlabeled_embeddings: y

    yt = torch.transpose(y, 1, 0)
    x2 = torch.mul(x, x)
    y2 = torch.mul(y, y)
    xy = torch.mm(x, yt)

    onex = torch.ones(1, y.size(0))
    oney = torch.ones(x.size(0), 1)

    x2s = torch.sum(x2, dim=1).unsqueeze(1)
    x22 = torch.mm(x2s, onex)

    y2s = torch.sum(y2, dim=1).unsqueeze(0)
    y22 = torch.mm(oney, y2s)

    dist = x22 + y22 - 2 * xy

    return dist


def acquire_new_sample(budget, candnamelist, emb_lab, emb_un):  # select diverse sampels based on embeddings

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
        v, _ = torch.min(v, dim=0)
        selectedid += [np.argmax((v.numpy()))]
        # print(np.max((v.numpy())))
        new_sample += [candnamelist[selectedid[-1]]]
        del candnamelist[selectedid[-1]]
        # similarity = torch.cat([similarity[:,:selectedid[-1]],similarity[:,selectedid[-1]+1:]],dim=1)
        emb_new = emb_un[selectedid[-1], :].unsqueeze(0)
        emb_un = torch.cat([emb_un[:selectedid[-1], :], emb_un[selectedid[-1] + 1:, :]], dim=0)
        addsimrow = cal_similarity_matrix(emb_new, emb_un)
        v = torch.cat((v[:selectedid[-1]], v[(selectedid[-1] + 1):]))
        v = torch.cat([v.unsqueeze(0), addsimrow])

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
    lbl_idx = np.random.randint(0, len(unlbl_idx) - 1, budget).tolist()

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
    return lbl_idx  # , unlbl_idx


def euclidean_distances(x, y, squared=True):
    """Compute pairwise (squared) Euclidean distances.
    """
    assert isinstance(x, np.ndarray) and x.ndim == 2
    assert isinstance(y, np.ndarray) and y.ndim == 2
    assert x.shape[1] == y.shape[1]

    x_square = np.sum(x * x, axis=1, keepdims=True)
    if x is y:
        y_square = x_square.T
    else:
        y_square = np.sum(y * y, axis=1, keepdims=True).T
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

    newidx = [np.random.randint(0, len(candidx))]
    restidx = list(set(candidx) - set(newidx))
    s0 = time.time()
    s = s0
    for i in range(num_budget - 1):
        tdist = dist[np.ix_(newidx, restidx)]
        tdist = tdist.min(axis=0)
        prob = (tdist.T / tdist.sum()).T
        newidx += np.random.choice(a=restidx, size=1, replace=False, p=prob).tolist()
        restidx = list(set(candidx) - set(newidx))

        if i % int(num_budget / 10) == 0:
            print('kmeans++ sampling ', i, time.time() - s)
            s = time.time()
    newidx = uidx[newidx]
    uidx = uidx.tolist()

    return newidx.tolist()


###badge for imagenet waiting for test
def kmeans_plus_partition(uidx, emb, num_budget, num_part):
    tuidx = uidx.copy()
    np.random.shuffle(tuidx)
    num_samples_group = int(len(uidx) / num_part)
    uidx_group = [tuidx[i * num_samples_group:(i + 1) * num_samples_group] for i in range(num_part)]
    newidx = []
    for i in range(num_part):
        newidx += kmeans_plus(uidx_group[i], emb, int(num_budget / num_part))

    return newidx


### uncertainty min max softmax output
def uncertainty_sampling(totpre, uidx, num_budget):
    uidx = np.array(uidx)
    prob = totpre[uidx, :].max(axis=1)
    newidx = uidx[np.argsort(prob)[:num_budget]]

    return newidx.tolist()


### entropy
def entropy_sampling(totpre, uidx, num_budget):
    batchsize = 2048 * 5

    uidx = np.array(uidx)
    # totpre = totpre1[uidx,:]
    totpre = torch.from_numpy(totpre)
    numitr = math.ceil(len(totpre) / batchsize)

    entropy = []
    for i in range(numitr):
        prob = totpre[i * batchsize:(i + 1) * batchsize, :].cuda()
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

        topprobs, _ = preds.max(dim=1)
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


# def margin_sampling_model(uidx, all_loader, classifier, model, num_budget, args):
#     if classifier is not None:
#         classifier.eval()
#     if model is not None:
#         model.eval()

#     margins = []
#     for cur_iter, (inputs, labels, _) in enumerate(all_loader):
#         if cur_iter % 10 == 1:
#             print(cur_iter)
#         if len(inputs.shape) == 5:
#             B, N, C, H, W = inputs.shape
#             inputs = inputs.view(B * N, C, H, W)
#             labels = labels.view(-1)
#         inputs = inputs.type(torch.cuda.FloatTensor)
#         inputs, labels = inputs.cuda(), labels.cuda(non_blocking=True)
#         with torch.no_grad():
#             if model is not None:
#                 preds = model(inputs)
#                 if classifier is not None:
#                     preds = classifier(preds)
#             else:
#                 preds = classifier(inputs)
#             preds = F.softmax(preds, dim=1)

#         topprobs, topprobs_idx = preds.topk(dim=1, k=2, largest=True, sorted=True)
#         batch_output_margins = topprobs[:, 0] - topprobs[:, 1]
#         margins += [batch_output_margins.cpu()]

#     margins = torch.cat(margins, dim=0)
#     idx = torch.sort(margins, descending=False).indices[:num_budget]
#     uidx = np.array(uidx)

#     if classifier is not None:
#         classifier.train()
#     if model is not None:
#         model.train()

#     if num_budget == 1:
#         return [uidx[idx]]
#     else:
#         return uidx[idx].tolist()

def margin_sampling_model(uidx, all_loader, classifier, model, num_budget, args):
    if classifier is not None:
        classifier.eval()
    if model is not None:
        model.eval()

    margins = []

    for cur_iter, (inputs, labels, _) in enumerate(all_loader):
        if cur_iter % 10 == 1:
            print(cur_iter)

        # Case 1: multi-view input, shape = [B, N, C, H, W]
        if len(inputs.shape) == 5:
            B, N, C, H, W = inputs.shape

            # [B, N, C, H, W] -> [B*N, C, H, W]
            inputs = inputs.view(B * N, C, H, W)
            inputs = inputs.type(torch.cuda.FloatTensor)
            inputs = inputs.cuda(non_blocking=True)

            with torch.no_grad():
                if model is not None:
                    preds = model(inputs)
                    if classifier is not None:
                        preds = classifier(preds)
                else:
                    preds = classifier(inputs)

                preds = F.softmax(preds, dim=1)

            # image-level margin: [B*N]
            topprobs, _ = preds.topk(dim=1, k=2, largest=True, sorted=True)
            image_margins = topprobs[:, 0] - topprobs[:, 1]

            # [B*N] -> [B, N]
            image_margins = image_margins.view(B, N)

            # group-level margin: [B]
            # 每组 N 张图的 margin 取 mean
            group_margins = image_margins.mean(dim=1)

            margins.append(group_margins.cpu())

        # Case 2: normal single-view input, shape = [B, C, H, W]
        else:
            inputs = inputs.type(torch.cuda.FloatTensor)
            inputs = inputs.cuda(non_blocking=True)

            with torch.no_grad():
                if model is not None:
                    preds = model(inputs)
                    if classifier is not None:
                        preds = classifier(preds)
                else:
                    preds = classifier(inputs)

                preds = F.softmax(preds, dim=1)

            topprobs, _ = preds.topk(dim=1, k=2, largest=True, sorted=True)
            batch_margins = topprobs[:, 0] - topprobs[:, 1]

            margins.append(batch_margins.cpu())

    # margins shape = [number of sample groups]
    margins = torch.cat(margins, dim=0)

    idx = torch.sort(margins, descending=False).indices[:num_budget]
    idx = idx.numpy()

    uidx = np.array(uidx)
    selected = uidx[idx].tolist()

    if classifier is not None:
        classifier.train()
    if model is not None:
        model.train()

    return selected