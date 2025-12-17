#python -m torch.distributed.launch --nproc_per_node=2 --master_port=54321 basicsr/train.py -opt options/train/DJI/NAFNet-width64.yml --launcher pytorch
export CUDA_VISIBLE_DEVICES=0
#python basicsr/train.py -opt options/train/IMU-NAF/IMUNAF.yml
torchrun --nproc_per_node=1 --master_port=1317 basicsr/train.py -opt options/train/NAF/NAF_110g.yml --launcher pytorch
