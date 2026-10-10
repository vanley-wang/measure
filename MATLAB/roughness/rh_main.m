%% 一、这部分代码用于生成毛刺球体的，生成的结果存储在objVol中 %%
clear;clc;
%% 生成毛刺
volSize = 400;% 定义体数据的大小
volMatrix = false(volSize, volSize, volSize);% 创建一个三维矩阵
[r, h] = deal(30, 100);% 定义圆锥的参数
[X, Y, Z] = meshgrid(1:volSize, 1:volSize, 1:volSize);% 生成网格
volMatrix((X-volSize/2).^2+(Y-volSize/2).^2 <= (Z*r/h).^2)=true;
%volshow(volMatrix);
%% 生成圆球
volSize = 400;
volCircle = false(volSize, volSize, volSize);
r = 100;  % 球的半径
center = volSize/2;
[X, Y, Z] = meshgrid(1:volSize, 1:volSize, 1:volSize); % 生成网格
volCircle((X-center).^2 + (Y-center).^2+(Z-center).^2<=r^2)=true;
%volshow(volCircle);
%% 毛刺与球体合并 
DownHalf = volMatrix(:,:,1:100); %size=400*400*100
UpHalf = flip(DownHalf, 3);      %size=400*400*100
mask3d = zeros([400 400 400], "logical"); % 毛刺矩阵
mask3d(:,:,301-80:400-80) = UpHalf;      
%% 四个方位的尖尖
upMask = mask3d;
downMask = flip(upMask,3);
rightMask = permute(upMask, [3 1 2]);
leftMask = flip(rightMask,1);
FrontMask = permute(upMask, [2 3 1]);
BackMask = flip(FrontMask,2);
%%x轴45°方位的尖尖
x45 = imrotate3(upMask|downMask, 45, [1 0 0], 'crop');
x135 = imrotate3(upMask|downMask, 135, [1 0 0], 'crop');
y45 = imrotate3(upMask|downMask, 45, [0 1 0], 'crop');
y135 = imrotate3(upMask|downMask, 135, [0 1 0], 'crop');
z45 = imrotate3(rightMask|leftMask, 45, [0 0 1], 'crop');    %16
z135 = imrotate3(rightMask|leftMask, 135, [0 0 1], 'crop');  %18
x45y45 = imrotate3(upMask|downMask, 126, [-1 1 0], 'crop');  %20
x135y135 = imrotate3(upMask|downMask, 55, [-1 1 0], 'crop'); %22

xy45 = imrotate3(upMask|downMask, 126, [-1 -1 0], 'crop');   %24
xy135 = imrotate3(upMask|downMask, 55, [-1 -1 0], 'crop');   %26
cvv = 26; 
objVol = volCircle|upMask|downMask|rightMask|leftMask|FrontMask|BackMask|x45|x135|y45|y135|z45|z135|x45y45|x135y135|xy45|xy135;
clear upMask; clear downMask; clear rightMask; clear leftMask; clear FrontMask; clear BackMask;
clear x45; clear x135; clear y45; clear y135; clear z45; clear z135; clear x45y45; clear x135y135; clear xy45; clear xy135;
volshow(objVol); % 显示
%% 二、这部分代码是把输入的图像放置在一个objsize*objsize*objsize的矩阵中心= %%
clear;clc;
cvv = 23; 
load("./rh_dir/rh3.mat"); % sum(img_src(:))
srcVol = img_src;
objSize = 200; % 中心填充
[rows,cols,deps] = size(srcVol);
objVol = zeros([objSize,objSize,objSize],'logical');
xAreas = (fix(objSize/2)-fix(rows/2)+1):(fix(objSize/2)+ceil(rows/2));
yAreas = (fix(objSize/2)-fix(cols/2)+1):(fix(objSize/2)+ceil(cols/2));
zAreas = (fix(objSize/2)-fix(deps/2)+1):(fix(objSize/2)+ceil(deps/2));
objVol(xAreas, yAreas, zAreas) = srcVol; clear srcVol;

%objVol(:,:,104:105)=0;
%% 显示用
%objVol(1:objSize,1:objSize,1) = 1; objVol(1:objSize,1,1:objSize) = 1;
%objVol(1,1:objSize,1:objSize) = 1; volshow(objVol);

%% 三、这部分代码是滤波用的，结果储存在文件夹内 %%
img_src_bin = objVol;
[rows, ~, ~] = size(img_src_bin);
src_psval = rh_GetPowerSpecVal(img_src_bin); %获取功率
% 计算原图的表面积
sum_val = 0.00;
for i = 1:rows
   t = img_src_bin(:,:,i);
   t2 = imfill(t,"holes");
   t2_edge = edge(t2,"canny");
   sum_val = sum_val + sum(t2_edge,'all');
end
fprintf("原图表面积=%f\n", sum_val);
% 滤波
n = 2;
for it=1:250
    fprintf("it=%d...\n", it);
    d = (it/1000.0) * rows;
    [img_bw3, cur_psval] = rh_ButWorFilter3(img_src_bin,'l',n,d);
    img_bw3_bin = imbinarize(img_bw3); %%二值化
    mat1 = img_src_bin;
    mat2 = img_bw3_bin;
    nonIntersecting = (mat1|mat2)-(mat1&mat2);
    %volshow(nonIntersecting);
    volume = sum(nonIntersecting(:));    
    vol(it) = volume/sum_val;
    psval(it) = sum(cur_psval(:))/sum(src_psval(:));
end

save(strcat("E:\YanData\04_XiaoLun\",num2str(cvv),'_rh_','.mat'), 'vol');
save(strcat("E:\YanData\04_XiaoLun\",num2str(cvv),'_power_','.mat'), 'psval');
plot(vol);hold on;
plot(psval);
xlabel('X轴:(0-0.1)*rows');
ylabel('Y轴:volume/area');
title('n=2,d=(0.0-0.1)*rows');
line(xlim, [0.95 0.95], 'Color', 'r', 'LineStyle', '--', 'LineWidth', 1);
line([50 50], ylim, 'Color', 'r', 'LineStyle', '--', 'LineWidth', 1);
ylim([0.0, 5.0]);



%% 对步骤三的计算结果，求取粗糙度
clear;clc;
load("E:\YanData\04_XiaoLun\23_power_.mat");
load("E:\YanData\04_XiaoLun\23_rh_.mat");
plot(vol);hold on;
plot(psval);
xlabel('X轴:(0-0.2)*rows');
ylabel('Y轴:volume/area');
title('n=2,d=(0.0-0.1)*rows');
line(xlim, [0.85 0.85], 'Color', 'r', 'LineStyle', '--', 'LineWidth', 1);
ylim([0.0, 5.0]);

obj_i = 88;
dif_last_val = 88.0;
for i=1:100
    dif_val = abs(psval(i)-0.85);
    if dif_val < dif_last_val
        dif_last_val = dif_val;
        obj_i = i;
    end
end
line([obj_i obj_i], ylim, 'Color', 'r', 'LineStyle', '--', 'LineWidth', 1);
fprintf("vol=%f\n", vol(obj_i));
























clc;
clear;
inputfolder = 'E:\DataSets\xiaolunwen_data\mts\40000_0004_Mode3D_1_SRC\';
outputfolder = 'E:\DataSets\xiaolunwen_data\mts\40000_0004_Mode3D_3_OUT\';
pngFiles = dir(fullfile(inputfolder, '*.png'));
for i = 1:length(pngFiles)
    fullFilePath = fullfile(inputfolder, pngFiles(i).name);
    img_src(:,:,i) = imread(fullFilePath);
    img_fil(:,:,i) = imfilter(img_src(:,:,i), fspecial('average',[5 5]));
end
[rows,cols,deps] = size(img_fil);
img_src_bin = imbinarize(img_fil); %%二值化

%-------------------------------------------------------------------------%
n = 3;
d = 0.050 * rows;
img_bw3 = rh_ButWorFilter3(img_src_bin,'l',n,d);
img_bw3_bin = imbinarize(img_bw3); %%二值化
for i = 1:length(pngFiles)
    str = sprintf('%04d.png', i);
    imwrite(squeeze(img_bw3_bin(:,:,i)), fullfile(outputfolder,str));
end
figure(1);
img_x = zeros(rows,cols,3,'uint8');
img_x(:,:,1) = img_src_bin(:,:,200)*255;
subplot(2, 2, 1), imshow(img_x);
img_y = zeros(rows,cols,3,'uint8');
img_y(:,:,2) = img_bw3_bin(:,:,200)*255;
subplot(2, 2, 2), imshow(img_y);
img_z = zeros(rows,cols,3,'uint8');
img_z = img_x + img_y;
subplot(2, 2, 3), imshow(img_z);


% ----------------------------------------------------------------------- %
clc;clear;
inputfolder = 'E:\DataSets\xiaolunwen_data\mts\40000_0004_Mode3D_2_BIN\';
pngFiles = dir(fullfile(inputfolder, '*.png'));
for i = 1:length(pngFiles)
    fullFilePath = fullfile(inputfolder, pngFiles(i).name);
    img_src_bin(:,:,i) = imread(fullFilePath);
end
[rows,cols,deps] = size(img_src_bin);
%滤波
n = 3;
d = 0.080 * rows;
img_bw3 = rh_ButWorFilter3(img_src_bin,'l',n,d);
img_bw3_bin = imbinarize(img_bw3); %%二值化
mat1 = img_src_bin;
mat2 = img_bw3_bin;
nonIntersecting =  (mat1|mat2)-(mat1&mat2);
volume = sum(nonIntersecting(:));

sum_val = 0;
for i = 1:400
    t = img_src_bin(:,:,i);
    t2 = imfill(t,"holes");
    t2_edge = edge(t2,"canny");
    sum_val = sum_val + sum(t2_edge,'all');
end
area = sum_val;
volume/sum_val
% ----------------------------------------------------------------------- %





% ----------------------------------------------------------------------- %
clc;clear;
inputfolder = 'E:\DataSets\xiaolunwen_data\mts\40000_0004_Mode3D_2_BIN\';
pngFiles = dir(fullfile(inputfolder, '*.png'));
for i = 1:length(pngFiles)
    fullFilePath = fullfile(inputfolder, pngFiles(i).name);
    img_src_bin(:,:,i) = imread(fullFilePath);
end
[rows,cols,deps] = size(img_src_bin);
%滤波
n = 3;
d = 0.080 * rows;
img_bw3 = rh_ButWorFilter3(img_src_bin,'l',n,d);
img_bw3_bin = imbinarize(img_bw3); %%二值化
mat1 = img_src_bin;
mat2 = img_bw3_bin;
nonIntersecting =  (mat1|mat2)-(mat1&mat2);
volume = sum(nonIntersecting(:));

sum_val = 0;
for i = 1:400
    t = img_src_bin(:,:,i);
    t2 = imfill(t,"holes");
    t2_edge = edge(t2,"canny");
    sum_val = sum_val + sum(t2_edge,'all');
end
area = sum_val;
volume/sum_val
% ----------------------------------------------------------------------- %



























































%% 合并
outputfolder = 'E:\DataSets\xiaolunwen_data\mts\ts_2\';
[rows,cols,deps] = size(img);
for i = 1:deps
    str = sprintf('%04d.png', i);
    imwrite(squeeze(img(:,i,:)), fullfile(outputfolder,str));
end
volshow(volCircle|upMask|downMask|leftMask|rightMask|FrontMask|BackMask);








volshow(permute(upMask, [3 1 2]));


downMask 


mask3d(:,:,301-80:400-80) = UpHalf;       
% 放置一个Down尖尖
mask3d(:,:,001+80:100+80) = DownHalf;   


retVol = volCircle|mask3d;



volshow(retVol);



mask3d = mask3d|flip(mask3d,3);  % 二个尖尖
mask3d = mask3d|permute(mask3d, [3 1 2]); % 四个尖尖
result = mask3d|sphereVolume;
volumeViewer(result);
img = squeeze(result(:,200,:));
img = img|imrotate(img, 45, 'crop');
imshow(img);





























im1 = img_src_bin(:,:,200);
im2 = img_bw3_bin(:,:,200);
subplot(2, 2, 4), imshow( (im1|im2)-(im1&im2) );


mat1 = img_src_bin;
mat2 = img_bw3_bin;
nonIntersecting =  (mat1|mat2)-(mat1&mat2);
sum(nonIntersecting(:))



for i = 1:length(pngFiles)
    str = sprintf('%04d.png', i);
    imwrite(squeeze(img_src_bin(:,:,i)), fullfile(outputfolder,str));
end





im1 = img_src_bin;
im2 = img_bw3_bin;
im = (im1&(~im2))|(im2&(~im1));
volumeViewer(im);


img = zeros(rows,cols,3,'uint8');
img(:,:,1) = img_src_bin(:,:,200)*255;
img(:,:,2) = img_bw3_bin(:,:,200)*255;
imshow(img)

%-------------------------------------------------------------------------%



for i = 1:length(pngFiles)
    str = sprintf('%04d.png', i);
    imwrite(squeeze(img_bin(:,:,i)), fullfile(outputfolder,str));
end

imgx = zeros(rows,cols,3,'uint8');
imgx(:,:,1) = img_src(:,:,200);
imgx(:,:,2) = img_src(:,:,200);imgx(:,:,3) = img_src(:,:,200);
imgy = img_bw3_bin(:,:,200);
[ImageButterEdge,count_n,border_n] =   (imgx, imgy,1);
imshow(ImageButterEdge);



[rows,cols] = size(imgx);
n = 3;
d = 0.025*rows;
imgx_bw2 = rh_ButWorFilter3(imgx,'l',n,d);

figure(1);
subplot(2, 2, 1), imshow(imgx);
subplot(2, 2, 2), imshow(imgx_bw2);




volumeViewer(img_fil);
img_src = squeeze(img(:,:,147));
img_src_bin = im2bw(img_src,graythresh(img_src));
img_fil = imfilter(img_src, fspecial('average',[5 5]));
img_fil_bin = im2bw(img_fil,graythresh(img_fil));
% 显示
subplot(2, 2, 1), imshow(img_src);
subplot(2, 2, 2), imshow(img_src_bin);
subplot(2, 2, 3), imshow(img_fil);
subplot(2, 2, 4), imshow(img_fil_bin);



img_bin = im2bw(img_src,graythresh(img_src));
imshow(img_bin);




n = 3;
d = 0.025*400.0;
img_bw3 = rh_ButWorFilter3(img,'l',n,d);
for i = 1:length(pngFiles)
    str = sprintf('%04d.png', i);
    imwrite(squeeze(img_bw3(:,:,i)), fullfile(outputfolder,str));
end


volumeViewer(img_bw3);


img_fft3 = fftn(img);
img_mod3 = 20*log(1+abs(img_fft3));
img_mod3 = fftshift(img_mod3);
max_val = max(img_mod3(:));
min_val = min(img_mod3(:));
img_f3 = (img_mod3-min_val)/(max_val-min_val);
img_f3 = uint8(255.0*img_f3);
for i = 1:length(pngFiles)
    str = sprintf('%04d.png', i);
    imwrite(squeeze(img_f3(:,:,i)), fullfile(outputfolder,str));
end

volumeViewer();





inputfolder = 'E:\DataSets\xiaolunwen_data\mts\40000_0004_Mode3D_CUT\';
pngFiles = dir(fullfile(inputfolder, '*.png'));
for i = 1:length(pngFiles)
    fullFilePath = fullfile(inputfolder, pngFiles(i).name);
    img(:,:,i) = imread(fullFilePath);
end


inputfolder = 'E:\DataSets\xiaolunwen_data\mts\40000_0004_Mode3D\';
outputfolder = 'C:\Users\BaoTing\Desktop\MTS\';
pngFiles = dir(fullfile(inputfolder, '*.png'));
for i = 1:length(pngFiles)
    fullFilePath = fullfile(inputfolder, pngFiles(i).name);
    oct_img(:,:,i) = imread(fullFilePath);
    str = sprintf('%04d.png', i);
    imwrite(squeeze(oct_img(370:370+399,:,i)), fullfile(outputfolder,str));
end










volumeViewer(img);


n = 3;
d = 0.025*400.0;
volumeViewer(rh_ButWorFilter3(img,'l',n,d));

iim = squeeze(img(:,200,:))
imshow(im2bw(img(:,:,160),graythresh(img(:,:,160))))


label = bwlabel(imbinarize(img(:,:,165)));  % 进行连通区域标记
stats = regionprops(label, 'Area');  % 获取连通区域的面积属性
[~, idx] = max([stats.Area]);  % 找到最大面积的区域的索引
maxComponent = ismember(label, idx);  % 提取最大连通区域
outputImage = maxComponent * 255;  % 将最大连通区域填充白色（或黑色）

imshow(outputImage);  % 显示最大连通区域图像






im_out_b = ButterworthFilter(Image_MaxCon,); 
img_b = imbinarize(img, graythresh(img));



n = 3;
d = 0.025*400.0;
im_out_b = rh_ButWorFilter3();





volshow(20*log(1+abs(fftshift(fftn(img)))));
volumeViewer(20*log(1+abs(fftshift(fftn(img)))));


% 读取图片
ImageSource = imread('./s_001.png');                       %原图
Image_Binary = im2bw(ImageSource,graythresh(ImageSource)); %二值图
Image_MaxCon = rh_GetBigConDom(Image_Binary);              %最大连通图
[height,width] = size(Image_Binary);                       %图片的尺寸
[ImageSourceEdge,count_o,border_o] = ImageExcision(ImageSource,Image_MaxCon,1);
% 布特沃兹滤波图
n = 3;
d = 0.025*height;
im_out_b = ButterworthFilter(Image_MaxCon,'l',n,d); 
im_out_bw = im2bw(im_out_b,graythresh(im_out_b));
[ImageButterEdge,count_n,border_n] = ImageExcision(ImageSource,im_out_bw,1);
% 显示图形
[n2,m2] = size(border_n);
ImageSourceMax = zeros(height,width,3,'uint8');
ImageButterMax = zeros(height,width,3,'uint8');
ImageSourceMax(:,:,1) = Image_MaxCon.*255;
ImageButterMax(:,:,2) = im_out_bw.*255;
ImageAdd = ImageButterMax + ImageSourceMax;
figure(1);
subplot(2,2,1);imshow(ImageSource);title('原图');
subplot(2,2,2);imshow(Image_Binary);title('二值图');
subplot(2,2,3);imshow(Image_MaxCon);title('最大连通图');
subplot(2,2,4);imshow(ImageSourceEdge);title('原始边缘标定');
figure(2);
subplot(2,2,1);imshow(im_out_b);title('巴特沃兹滤波');
subplot(2,2,2);imshow(ImageSourceMax);title('巴特沃兹滤波二值图');
subplot(2,2,3);imshow(ImageButterMax);title('滤波边缘标定');
subplot(2,2,4);imshow(ImageSourceMax+ImageButterMax);title('滤波前后叠加');
%求粗糙度
sumx = sum(sum(ImageAdd(:,:,1)==255&ImageAdd(:,:,2)==0&ImageAdd(:,:,3)==0)) 
+sum(sum(ImageAdd(:,:,1)==0&ImageAdd(:,:,2)==255&ImageAdd(:,:,3)==0));
ronghness = sumx/n2;
fprintf("总面积 = %d,单位长度面积 = %f\n",sumx,ronghness);
%函数2、巴特沃斯滤波器
function [ output_image ] = ButterworthFilter( image ,mold,n,d)
%   本函数为巴特沃斯滤波器，用于对图像进行巴特沃斯滤波
%   image参数为读入的图像矩阵；
%   mold参数为巴特沃斯滤波器的工作模式，有‘l’与‘h’可选，l为低通滤波，h为高通滤波；
%   n 参数为巴特沃斯滤波器的阶数；
%   d 参数为巴特沃斯滤波器的截止频率。
    hight=size(image,1);
    wide=size(image,2);
 
    fftim = fftshift(fft2(double(image)));
    [x,y] = meshgrid(floor(-wide/2):floor(wide/2)-1, floor(-hight/2):floor(hight/2)-1);
 
    B = sqrt(2) - 1; % 定义巴特沃斯滤波器中的参数B
    D = sqrt(x.^2 + y.^2); % 计算各点到图像中心的距离
    %定义滤波器函数
    if mold == 'l'
        hhp = 1 ./ (1 + B * ((D ./ d).^(2 * n)));
    elseif mold == 'h'
        hhp = 1 ./ (1 + B * ((d ./ D).^(2 * n)));
    end
    %将滤波器的矩阵维度与图像的矩阵维度匹配
    [~,~,page]= size(image);
    hhp1 = hhp;
    i = 1;
    while i < page
        hhp1 = cat(3,hhp1,hhp);
        i = i + 1;
    end 
    hhp = hhp1;
    %滤波
    out_spec_centre = fftim .* hhp;
    %象限转换
    out_spec = ifftshift(out_spec_centre);
    %反变换并取实部
    out = real(ifft2(out_spec));
    %归一化
    out = (out - min(out(:))) / (max(out(:)) - min(out(:)));
    %反归一化图像
    output_image = uint8(255*out);
end

function ret=fun_edgex(Input_image) %zhoujinhao add (提取图像的边缘)
    ret_img = Input_image;
    [height,width]=size(Input_image);
    for i_x = 1:(height)
        for j_x = 1:(width) %扫描每一个像素
            if (i_x>1&&i_x<height&&j_x>1&&j_x<width)
                if Input_image(i_x,j_x)==1
                    ret_img(i_x,j_x)=~(Input_image(i_x-1,j_x)&&Input_image(i_x+1,j_x)&&Input_image(i_x,j_x-1)&&Input_image(i_x,j_x+1));
                end
            end
        end
    end
    ret = ret_img;
end




clear;clc;
img = imread("E:\DataSets\xiaolunwen_data\0180.png");
imgx = img;
x1 = 125; 
y1 = 130; 
x2 = x1+130; 
y2 = y1+130; 
imgx(x1,y1:y2)=0; imgx(x1:x2,y1)=0;
imgx(x1:x2,y2)=0; imgx(x2,y1:y2)=0;

imshow(imgx);

imwrite(img(x1-100:x2+100,y1-100:y2+100),  "E:\DataSets\xiaolunwen_data\c330.png");




clc;clear;
inputfolder = 'E:\DataSets\xiaolunwen_data\mts\40000_0004_Mode3D_2_bin\';
outputfolder = 'E:\DataSets\xiaolunwen_data\mts\40000_0004_Mode3D_1_SRC75\';
pngFiles = dir(fullfile(inputfolder, '*.png'));
imgx = zeros([400 400], 'logical');
scaleFactor = 3/4;
for i = 1:length(pngFiles)
    fullFilePath = fullfile(inputfolder, pngFiles(i).name);
    img = imread(fullFilePath);
    resizedImage = imresize(img, scaleFactor);
    [h, w] = size(resizedImage);
    imgx(201-(h/2):200+(h/2),201-(w/2):200+(w/2)) = resizedImage;
    imwrite(imgx, fullfile(outputfolder,sprintf('%04d.png', i)));
end










clc;
clear;
inputfolder = 'E:\DataSets\xiaolunwen_data\mts\40000_0004_Mode3D_2_BIN\';
outputfolder = 'E:\DataSets\xiaolunwen_data\mts\40000_0004_Mode3D_4_RES\';
EdgOutDir = 'E:\DataSets\xiaolunwen_data\mts\40000_0004_Mode3D_5_EDG\';
pngFiles = dir(fullfile(inputfolder, '*.png'));
imgx = zeros([400 400], 'logical');
scaleFactor = 3/4;
for i = 1:length(pngFiles)
    fullFilePath = fullfile(inputfolder, pngFiles(i).name);
    ori_img = imread(fullFilePath);ori_img = imfill(ori_img,'hole');

    [ImageButterEdge,count_n,border_n] = rh_GetBwExcision(ori_img);
    imwrite(ImageButterEdge, fullfile(EdgOutDir,sprintf('%04d.png', i)));

    img_src(:,:,i) = ori_img;
    scaleFactor = 3/4; %缩小到3/4
    resizedImage = imresize(ori_img, scaleFactor);
    [h, w] = size(resizedImage);
    imgx(201-(h/2):200+(h/2),201-(w/2):200+(w/2)) = resizedImage;
    imwrite(imgx, fullfile(outputfolder,sprintf('%04d.png', i)));
    img_res(:,:,i) = imgx;
end

% 求表面积
clc;
clear;
inputfolder = 'E:\DataSets\xiaolunwen_data\mts\40000_0004_Mode3D_3_OUT\';
pngFiles = dir(fullfile(inputfolder, '*.png'));
sum_val=0;
for i = 1:length(pngFiles)
    fullFilePath = fullfile(inputfolder, pngFiles(i).name);
    ori_img = imread(fullFilePath);ori_img = imfill(ori_img,'hole');
    [ImageButterEdge,count_n,border_n] = rh_GetBwExcision(ori_img);
    sum_val = sum_val + sum(ImageButterEdge(:));
end
sum_val

figure(1);imshow(imfill(img_src(:,:,50),'hole'));
figure(2);imshow(img_src(:,:,50));

% 读文件夹下的png文件为一个矩阵
clc;clear;
inputfolder = './rh_dir/3';
pngFiles = dir(fullfile(inputfolder, '*.png'));
for idx = 1:length(pngFiles)
    fullFilePath = fullfile(inputfolder, pngFiles(idx).name);
    ori_img = imread(fullFilePath);
    img_src(:,:,idx) = ori_img(41-38:240-38, 101+72:300+72);
end

%imshow(img_src(41-38:240-38, 101+72:300+72,95));

volshow(img_src);

img_src = logical(img_src);
save("./rh_dir/rh3.mat", 'img_src');

volshow(img_src);

%mat1:ori_img(101-55:300-55,101-2:300-2)














