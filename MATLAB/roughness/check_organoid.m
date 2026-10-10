clc
clear
%% 数据读取
% 读取 mat 文件
SamplePath ='X:/sambashare/Essay/Data/FXN/20230703/seg/F8.mat';
Data_Seg = load(SamplePath).Data_Seg;

% 读取 png 文件
% Data_Seg = zeros(512,800,800);
% Datalist = dir([SamplePath, '/*.png']);
% for i = 1:length(Datalist)
%     slice = imread(fullfile(SamplePath,Datalist(i).name));
%     Data_Seg(:,:,i) = slice;
% end
% Data_Seg = imbinarize(Data_Seg);
% clear SamplePath slice i

%% Process
% 孔洞填充
Data_Fill = zeros(512,800,800);
for i = 1:800
    img_seg = Data_Seg(:,:,i);
    img_fill = imfill(img_seg,'holes');
    Data_Fill(:,:,i) = img_fill;
end
clear img_seg img_fill i Data_Seg

% 获得类器官列表
FF = bwlabeln(Data_Fill);
Volume = regionprops(FF,'Area');
Volume = cell2mat(struct2cell(Volume));
Fill_Pixel_list = regionprops(FF,'PixelIdxList');
clear FF

% 设定所需计算粗糙度的类器官数量，并获得它们的Index
Number_Analysis = 3;
Index = zeros(Number_Analysis,1);
Volume_descend = sort(Volume,'descend');
for i = 1:Number_Analysis
    Index(i) = find(Volume == Volume_descend(i));
end
clear i volume Volume_descend

% 对选取的类器官分别进行处理
Data_Fill_ROI = zeros(512,800,800);
for j = 1:length(Index)
    Index_Temp = Fill_Pixel_list(Index(j)).PixelIdxList;
    for i = 1:length(Index_Temp)
        Data_Fill_ROI(Index_Temp(i)) = Data_Fill(Index_Temp(i));
    end
    clear i Index_Temp
end