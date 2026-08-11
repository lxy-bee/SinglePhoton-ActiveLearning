#！/bin/bash


dataset='SPD_real'
dataset_path='/root/autodl-tmp/AL_SPI-main/data/SPD_real/'
selfmodel_path='./pretrain/res50_byol_eman_200ep.pth.tar'
feas_path='./pretrain/'
outpath_base='/root/autodl-tmp/AL_SPI-main/res/realworld_batch20/'


for iexp in '5'
do	
    
    for isamp in 'random' 'entropy' 'margin'  
    do
        python /root/autodl-tmp/AL_SPI-main/train.py --expid $iexp --sampling_strategy $isamp --outpath_base $outpath_base --dataset_name $dataset --dataset_path $dataset_path --al_budget "[20]*10" --train_eps 200 --lr 0.15 --cls_lr 0.1 --weight_decay 0.0 --milestone '120,160' --early_stop 200 --batchsize_train 512 --grad_accu 1 --batchsize_al_forward 256 --batchsize_evaluation 256 --training_mode 2 --classifier_type "Linear" --classifier_dim '512,512,11' --network "res18" --selfmodel_path $selfmodel_path
    
    done
    
done
		
        
        
for isamp in 'random' 'entropy' 'margin' 
do
    python /root/autodl-tmp/AL_SPI-main/res_array.py --path_base $outpath_base --dataset_name $dataset --prefix1 $dataset"_"$isamp"_exp" --prefix2 "_training_strategy2" --num_exp "[i for i in [1,2,5]]" --res_name "totacc_"$isamp"_ft.npy"

done
#'entropy' 'coreset'