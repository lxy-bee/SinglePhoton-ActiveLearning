#!/bin/bash

dataset='SPD_real'
dataset_path='../data/SPD_real/'
selfmodel_path='../pretrain/res50_byol_eman_200ep.pth.tar'

sampling_methods=('batch_inconsistency_learnability')
test_splits=('test')
num_photon_list=(4)

for num_photon in "${num_photon_list[@]}"
do
    echo "############################################################"
    echo "当前仿真数据数量: $num_photon"
    echo "训练形式: 1真值 + ${num_photon}仿真"
    echo "############################################################"

    for test_split in "${test_splits[@]}"
    do
        echo "########################################"
        echo "当前测试集: $test_split"
        echo "当前仿真数量: $num_photon"
        echo "########################################"

        outpath_base="../res/sim${num_photon}/${test_split}/"

        for isamp in "${sampling_methods[@]}"
        do
            echo "========================================"
            echo "开始运行采样方法: $isamp"
            echo "测试集: $test_split"
            echo "仿真数量: $num_photon"
            echo "========================================"

            for iexp in '1' '2' '3'
            do
                echo "运行实验 $iexp，采样方法: $isamp，测试集: $test_split，仿真数量: $num_photon"

                python ../train.py \
                    --expid $iexp \
                    --sampling_strategy $isamp \
                    --outpath_base $outpath_base \
                    --dataset_name $dataset \
                    --dataset_path $dataset_path \
                    --test_split $test_split \
                    --num_generate_photon $num_photon \
                    --al_budget "[20]*10" \
                    --train_eps 100 \
                    --lr 0.005 \
                    --cls_lr 0.1 \
                    --weight_decay 0.0 \
                    --milestone '60,80' \
                    --early_stop 100 \
                    --batchsize_train 64 \
                    --grad_accu 1 \
                    --batchsize_al_forward 128 \
                    --batchsize_evaluation 128 \
                    --training_mode 2 \
                    --classifier_type "Linear" \
                    --classifier_dim '512,512,11' \
                    --network "res18" \
                    --selfmodel_path $selfmodel_path \
                    --test_independent 1
            done

            echo "开始处理采样方法 $isamp 在测试集 $test_split，仿真数量 $num_photon 上的结果"

            python ../res_array.py \
                --path_base $outpath_base \
                --dataset_name $dataset \
                --prefix1 "${dataset}_${isamp}_exp" \
                --prefix2 "_training_strategy2" \
                --num_exp "[i for i in range(1,4)]" \
                --res_name "totacc_"$isamp"_"$test_split"_sim"$num_photon"_ft.npy"

            echo "采样方法 $isamp，测试集 $test_split，仿真数量 $num_photon 运行完成"
            echo ""
        done
    done
done

echo "所有仿真数量、所有采样方法和所有测试集运行完成！"
