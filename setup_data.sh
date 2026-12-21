#!/usr/bin/env bash
# Downloads the TrashNet images and the ImageNet-pretrained MobileNetV3-Large weights into ./data
set -e
mkdir -p data && cd data
git clone --depth 1 https://github.com/garythung/trashnet.git trashnet_src
unzip -q -o trashnet_src/data/dataset-resized.zip -d .
mv dataset-resized trashnet
git clone --depth 1 https://github.com/d-li14/mobilenetv3.pytorch.git m3_src
cp m3_src/pretrained/mobilenetv3-large-1cd25616.pth .
rm -rf trashnet_src m3_src __MACOSX
echo "Data ready: data/trashnet and data/mobilenetv3-large-1cd25616.pth"
