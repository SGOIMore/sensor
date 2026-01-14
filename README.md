#----------------源代码--------------------#
make_dataset.py 数据集制作
complex_noise_generator.py 提供叠加噪声的方法
clean_signal_generator.py 提供生成多种频率叠加的波形
check_dataset.py 




#----------------文件夹------------------#
dataset 生成的数据集
noise_dataset 各种噪声源，来自于noise92x以及NIST数据集
venv 虚拟环境





#----------------相关----------------#
requirements.txt  需要的库





-multi_channel_denose
    - __pycache__
    - dataset
    - noise_dataset
    - venv
    - Sensor_DnCNN_Project
        - train_1d_demo.py
        - pth 文件命名为训练轮数-卷积核长度-padding数
    - check_dataset.py
    - clean_signal_generator.py
    - complex_noise_generator.py
    - make_dataset.py
    - requirement.txt
    - README.md