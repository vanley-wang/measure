% ----------------------------------------------------------------------- %
clc;clear;
inputfolder = 'E:\DataSets\xiaolunwen_data\mts\40000_0004_Mode3D_2_BIN\';
pngFiles = dir(fullfile(inputfolder, '*.png'));
for i = 1:length(pngFiles)
    fullFilePath = fullfile(inputfolder, pngFiles(i).name);
    img_src_bin(:,:,i) = imread(fullFilePath);
end
[rows,cols,deps] = size(img_src_bin);
src_psval = rh_GetPowerSpecVal(img_src_bin); %获取功率
%滤波
n = 2;
for it=1:100
    d = (it/1000.0) * rows;
    [img_bw3, cur_psval] = rh_ButWorFilter3(img_src_bin,'l',n,d);
    img_bw3_bin = imbinarize(img_bw3); %%二值化
    mat1 = img_src_bin;
    mat2 = img_bw3_bin;
    nonIntersecting =  (mat1|mat2)-(mat1&mat2);
    volume = sum(nonIntersecting(:));    
    sum_val = 0;
    for i = 1:rows
        t = img_src_bin(:,:,i);
        t2 = imfill(t,"holes");
        t2_edge = edge(t2,"canny");
        sum_val = sum_val + sum(t2_edge,'all');
    end
    area = sum_val;
    vol(it) = volume/sum_val;
    psval(it) = sum(cur_psval(:))/sum(src_psval(:));
it 
end
plot(vol);hold on;
plot(psval);
xlabel('X轴:(0-0.2)*rows');
ylabel('Y轴:volume/area');
title('n=2,d=(0.0-0.2)*rows');
line(xlim, [1 1], 'Color', 'r', 'LineStyle', '--', 'LineWidth', 1);
line([50 50], ylim, 'Color', 'r', 'LineStyle', '--', 'LineWidth', 1);
ylim([0.0, 5.0]);





% ----------------------------------------------------------------------- %
clc;clear; 
% 读取原始三维矩阵
inputfolder = 'E:\DataSets\xiaolunwen_data\mts\40000_0004_Mode3D_2_BIN\';
pngFiles = dir(fullfile(inputfolder, '*.png'));
for i = 1:length(pngFiles)
    fullFilePath = fullfile(inputfolder, pngFiles(i).name);
    img_src_bin(:,:,i) = imread(fullFilePath);
end
for i = 1:30
    % 缩小原始三维矩阵
    scaleFactor = (i+70)/(100.0); % 1.00-0.70
    img_mat3dx = zeros([400 400 400], "logical");
    resizedImage = imresize(img_src_bin, scaleFactor);
    [rows,cols,deps] = size(resizedImage);
    img_mat3dx(201-(rows/2):200+(rows/2), 201-(cols/2):200+(cols/2), ...
           201-(deps/2):200+(deps/2)) =  resizedImage;
    %滤波前的矩阵：img_mat3dx
    %滤波后的矩阵：img_src_bib
    [~,~,dpps] = size(img_mat3dx); 
    n = 3; d = 0.010 * dpps;
    img_bw3 = rh_ButWorFilter3(img_mat3dx,'l',n,d); % 滤波
    img_bw3_bin = imbinarize(img_bw3); % 二值
    %计算粗糙度
    area_val = rh_GetAreaVal(img_mat3dx); % 获取滤波前的表面积
    mat1 = img_mat3dx; mat2 = img_bw3_bin;
    nonIntersecting = (mat1|mat2)-(mat1&mat2);
    volume = sum(nonIntersecting(:));
    vol(i) = volume/area_val;
    i
end
plot(71:100, vol);
set(gca, 'XDir','reverse')
xlabel('X轴:scaleFactor(%)');
ylabel('Y轴:volume/area');
title('scaleFactor');

% ----------------------------------------------------------------------- %
% 功率谱问题
clc;clear; 
% 读取原始三维矩阵
inputfolder = 'E:\DataSets\xiaolunwen_data\mts\40000_0004_Mode3D_2_BIN\';
pngFiles = dir(fullfile(inputfolder, '*.png'));
for i = 1:length(pngFiles)
    fullFilePath = fullfile(inputfolder, pngFiles(i).name);
    img_src_bin(:,:,i) = imread(fullFilePath);
end
[ps_sumval, ~] = rh_GetPowerSpecVal(img_src_bin);




