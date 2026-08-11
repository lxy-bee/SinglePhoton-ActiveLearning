# -*- coding: utf-8 -*-
"""
Created on Fri Mar 28 12:25:52 2025

@author: wenzt
"""

import matplotlib
import matplotlib.pyplot as plt
font = {'size': 26}#font = {'family' : 'Computer Modern Roman', 'weight' : 'normal','size'   : 22}
line = ['-','-.','-*','-^','-+','-d','-s','--']*10
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
          '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf'] *10

import numpy as np
import os
import torch

from dataset_model_origin import get_augmentation, get_dataset, get_network
from utils import get_output_emb

import argparse

parser = argparse.ArgumentParser(description='')

parser.add_argument('--dataset_name', default='SPD_real', type=str,
                    help='name of dataset [imagenet, feas, cifar10, imagenet100, pets, vic_cape_howe, cifar10LT]')
parser.add_argument('--dataset_path', default='/root/autodl-tmp/AL_SPI-main/data/SPD_real/', type=str,
                    help='for fine-tune and freezing & mlp')
parser.add_argument('--num_generate_photon', default=5, type=int,
                    help='num of generated single-photon images')

parser.add_argument('--network', default='res18', type=str,
                    help='[res18,res50,clip_ViT-B/32,clip_ViT-B/16]')

parser.add_argument('--batchsize_al_forward', default=512*1, type=int,##128
                    help='path of testset label')
parser.add_argument('--classifier_dim', default='512,512,11', type=str,
                    help='dims of classifier')

parser.add_argument('--training_mode', default=2, type=int,
                    help='0:MLP_proxy(ours), 1:freezing encoder and training classifier, 2:Fine-tuning, 3:LP-FT')
parser.add_argument('--classifier_type', default='Linear', type=str,
                    help='Linear or MLP')

parser.add_argument('--num_workers', default=8, type=int,#24
                    help='for dataloader')


args = parser.parse_args()


#'random' 'badge' 'batch_inconsistency_learnability' 'coreset' 'entropy' 'margin'
path_checkpoint = '/root/autodl-tmp/AL_SPI-main/res/realworld_batch20/SPD_real/SPD_real_batch_inconsistency_learnability_exp1_training_strategy2/checkpoint_60_.pth.tar'
path_outputfigs = '/root/autodl-tmp/AL_SPI-main/ress'
path_alidx = '/root/autodl-tmp/AL_SPI-main/res/realworld_batch20/SPD_real/SPD_real_batch_inconsistency_learnability_exp1_training_strategy2/alidx.npy'
path_totlabel = '/root/autodl-tmp/ress/totlabel.npy'
indim_classifier = 512
outdim_classifier = 11

### generate features of the trained model
transform_test = get_augmentation(args, train = False)
allset = get_dataset(args, transform_test, index = None, train = True, random_single = 0 )
all_loader = torch.utils.data.DataLoader(
    allset,
    batch_size = args.batchsize_al_forward,
    num_workers = args.num_workers,
    shuffle = False,
    drop_last = False
)


model = get_network(args)
model.fc = torch.nn.Identity() 
classifier = torch.nn.Linear(indim_classifier, outdim_classifier)

checkpoint = torch.load(path_checkpoint, map_location=torch.device('cpu'))
model.load_state_dict(checkpoint['model_state_dict'])
classifier.load_state_dict(checkpoint['classifier_state_dict'])

model.cuda()
classifier.cuda()

totpre, alfeas = get_output_emb(all_loader, classifier, True, args, model)
np.save( os.path.join(path_outputfigs, 'ours_pre_exp1_ckpt100.npy'), totpre )
np.save( os.path.join(path_outputfigs, 'ours_feas_exp1_ckpt100.npy'), alfeas )


##get test prediction

testset = get_dataset(args, transform_test, index = None, train = False, random_single = 2 )
test_loader = torch.utils.data.DataLoader(
    testset,
    batch_size = args.batchsize_al_forward,
    num_workers = args.num_workers,
    shuffle = False,
    drop_last = False
)

totpre, _feas = get_output_emb(test_loader, classifier, True, args, model)
np.save( os.path.join(path_outputfigs, 'random_test.npy'), totpre )



# ###load alidx, totlabel
# alidx = np.load(path_alidx)
# totlabel = np.load(path_totlabel)

# ### tsne
# from sklearn.manifold import TSNE
# tsne = TSNE(n_components=2, random_state=42, perplexity=30)
# features_2d = tsne.fit_transform(alfeas)
# np.save( os.path.join(path_outputfigs, 'features_2d.npy'), features_2d )

# def plot_feas_w_lbl(X_embed_wrn, totlabel, classname = None, lblidx = None, outputpath = None):

#     #classname = {0:'plane', 1:'car',2:'bird',3:'cat',4:'deer',5:'dog',6:'frog',7:'horse',8:'ship',9:'truck'}
#     class_feas = {}
#     for i in range(len(X_embed_wrn)):
#         if totlabel[i] in class_feas:
#             class_feas[totlabel[i]] = np.vstack(( class_feas[totlabel[i]], X_embed_wrn[i,:]))
#         else:
#             class_feas[totlabel[i]] = np.array([X_embed_wrn[i,:]])


#     plt.figure(figsize=(12, 12))
#     for i in range(max(totlabel)+1):
#         if i in class_feas:
#             if classname is None:
#                 plt.plot(class_feas[i][:,0], class_feas[i][:,1], '+', markersize = 4)
#                 # plt.plot(class_feas[i][:,0], class_feas[i][:,1], '+', label = 'cluster' + str(i), markersize = 4)
#             else:
#                 plt.plot(class_feas[i][:,0], class_feas[i][:,1], '.', label = classname[i], markersize = 4)
#     #plt.plot(X_embedded_pl03[lbl_idx20,0], X_embedded_pl03[lbl_idx20,1],'k+',label = 'labeled')

#     #idx = list( set(lbl_idx30) - set(al_lbl_idx) )
#     if lblidx is not None:
#         if classname is None:
#             plt.plot(X_embed_wrn[lblidx,0], X_embed_wrn[lblidx,1],'k*', markersize = 4)
#         else:
#             plt.plot(X_embed_wrn[lblidx,0], X_embed_wrn[lblidx,1],'k*',label = 'labeled samples', markersize = 4)
#     #plt.plot(X_embed_wrn[new,0], X_embed_wrn[new,1],'k*',label = 'new')
    
#     if classname is not None:
#         plt.legend(prop=font, bbox_to_anchor=(1, 0.75), markerscale=4)
#     # plt.xlabel('frame number',font)
#     # plt.ylabel("error(degree)",font)
#     #plt.title('cifar10, self-supervised feature',font)
#     #plt.grid()
#     plt.axis('off')
#     plt.tick_params(labelsize=23)
    
#     if outputpath is not None:
#         #plt.savefig(outputpath + '.pdf', format='pdf', bbox_inches='tight')
#         plt.savefig(outputpath + '.png', bbox_inches='tight')

#     return

# classname ={0: 'Building', 1: 'Electric Bicycle', 2: 'Garbage Bin', 3: 'Traffic Barrier',
#     4: 'Person', 5: 'Unmanned Surface Vehicle', 6: 'Fire Hydrant',
#     7: 'Apple', 8: 'Banana', 9: 'Cap', 10: 'Watter Bottle'}

# plot_feas_w_lbl(features_2d, totlabel, classname = classname, lblidx = alidx[:100], outputpath = os.path.join(path_outputfigs, 'ours_ckpt100'))


