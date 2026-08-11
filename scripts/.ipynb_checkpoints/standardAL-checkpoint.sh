#！/bin/bash


dataset='SPD_real'
dataset_path='./data/SPD_real/'
selfmodel_path='./pretrain/res50_byol_eman_200ep.pth.tar'
feas_path='./pretrain/'
isamp='badge'
outpath_base='./res/'


for iexp in '1' '2' '3' 
do	
	
	python train.py --expid $iexp --sampling_strategy $isamp --outpath_base $outpath_base --dataset_name $dataset --dataset_path $dataset_path --al_budget "[200]*10" --train_eps 100 --lr 0.1 --cls_lr 0.1 --weight_decay 0.0 --milestone '60,80' --early_stop 100 --batchsize_train 512 --grad_accu 1 --batchsize_al_forward 512 --batchsize_evaluation 1024 --training_mode 2 --classifier_type "Linear" --classifier_dim '512,512,10' --network "res18" --selfmodel_path $selfmodel_path 
done
		
python res_array.py --path_base $outpath_base --dataset_name $dataset --prefix1 $dataset"_"$isamp"_exp" --prefix2 "_training_strategy2" --num_exp "[i for i in range(1,4)]" --res_name "totacc_"$isamp"_ft.npy"
