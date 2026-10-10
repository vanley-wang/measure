clc
clear all
close all

%% 1、读取文件夹中不同时间点的分割图像，并保存为mat文件

SamplePath0 =' \SegmentResult\B2\';  

for LOOP=[0503]% [0427 0428 0429 0430 0501 0502 0503 ]
 
    load('P4_20230117_D6.mat'); % 3D 分割结果 计算实体细胞体积 
    [size_z,size_x,size_y]=size(Data_Seg);
    %遍历每一帧图像
    for i= 1:size_y;       
        img_Seg= Data_Seg(:,:,i);                                                          
 
        img_Fill = imfill(img_Seg,'holes');                      % 孔洞填充   
        Data_Fill(:,:,i) = img_Fill;                             % 3D 分割+填充结果：计算整个外部体积          
    end   
    
    % 六连通区域（上下左右前后） 计算表面像素数目     
    Data_Edge=zeros(size_z,size_x,size_y);
    for i=2:size_y-1
        i
        for j=2:size_x-1
            for k=2:size_z-1
              Temp_6=Data_Fill(k-1:k+1,j-1:j+1,i-1:i+1);              
              Temp_R=(6-Temp_6(2,2,1)-Temp_6(2,2,3)-Temp_6(1,2,2)-Temp_6(2,1,2)-Temp_6(2,3,2)-Temp_6(3,2,2))*Temp_6(2,2,2);
              Data_Edge(k,j,i)=Temp_R;                           
            end
        end
    end    
%     
    save(('P4_20230117_D6_Process.mat'),'Data_Edge','Data_Fill','Data_Seg'); % 保存结果为mat文件
end
%% 2、数据分析
 
LOOP=0503;
load ('P4_20230117_D6_Process.mat')

%%%%%%%%%%% 2.1 1）连通区域识别 %%%%%%%%%%%
Num_Analysis=100; % 分析数目 输入

CC=bwlabeln(Data_Fill);
stats_area = regionprops(CC,'Area'); %连通区域面积
stats_area = cell2mat(struct2cell(stats_area));  %连通区域大小的矩阵
stats_index= regionprops(CC,'PixelIdxLis');
index_cell=struct2cell(stats_index);            %连通区域像素
s = regionprops(CC,'centroid');
stats_centroids = cat(1, s.Centroid);

%%%%%%%%%%%% 2.1 2）连通区域排序  %%%%%%%%%%%
stats_area_descend=sort(stats_area,'descend');
if length(stats_index) >Num_Analysis
    for i=1:Num_Analysis
        Temp_index=find(stats_area==stats_area_descend(i));
        for j=1:length(Temp_index)
            [index(i+j-1)]=Temp_index(j);
        end
        i=i+length(Temp_index)-1;
    end
end
Organoids_volume(1:Num_Analysis)=stats_area_descend(1:Num_Analysis);

%%%%%%%%%%%% 2.2 计算表面积 及 实体细胞体积 %%%%%%%%%%%% 

%全部分析数目的类器官信息 如 100 ；对应 Data_Seg_ROI1为单个类器官的信息
Data_Seg_ROI=zeros(512,800,800);
Data_Edge_ROI=zeros(512,800,800);
Data_Fill_ROI=zeros(512,800,800);



for j=1:Num_Analysis
    % 当前分析的单个类器官信息
    Data_Seg_ROI1=zeros(512,800,800);
    Data_Edge_ROI1=zeros(512,800,800);
    Data_Fill_ROI1=zeros(512,800,800);
    
    Index_Temp=stats_index(index(j)).PixelIdxList;
    for i=1:length(Index_Temp)
        %         i=i+1
        % 单个类器官的像素信息
        Data_Seg_ROI1(Index_Temp(i))=Data_Seg(Index_Temp(i));
        Data_Edge_ROI1(Index_Temp(i))=Data_Edge(Index_Temp(i));
        Data_Fill_ROI1(Index_Temp(i))=Data_Fill(Index_Temp(i));
        % 全部分析数目的类器官像素信息
        Data_Seg_ROI(Index_Temp(i))=Data_Seg(Index_Temp(i));
        Data_Edge_ROI(Index_Temp(i))=Data_Edge(Index_Temp(i));
        Data_Fill_ROI(Index_Temp(i))=Data_Fill(Index_Temp(i));
    end
    
     %全部分析数目的类器官 计算结果
    Organoids_Surface(j)=sum(sum(sum(Data_Edge_ROI1)));
    Organoids_Volume(j)=sum(sum(sum(Data_Fill_ROI1)));
    Cell_Volume(j)=sum(sum(sum(Data_Seg_ROI1)));
end

% 显示质心
figure,
for i=1:Num_Analysis
    scatter3(stats_centroids(index(i),1),stats_centroids(index(i),2),stats_centroids(index(i),3)),hold on
end
hold off

% 存储图片
for i=1:800
    img1=Data_Seg_ROI(:,:,i);
    imwrite(img1,strcat(SamplePath0,num2str(LOOP,'%04d'),'_100\',num2str(i,'%03d'),'.png'))
end
for i=1:800
    img1=Data_Edge_ROI(:,:,i);
    imwrite(img1,strcat(SamplePath0,num2str(LOOP,'%04d'),'_100_Edge\',num2str(i,'%03d'),'.png'))
end
save(strcat(SamplePath0,num2str(LOOP,'%04d'),'.mat'),'Data_Edge','Data_Fill','Data_Seg','Data_Seg_ROI','Data_Edge_ROI','Data_Fill_ROI');

%%%%%%%%%%%%%%%%%%% 结果： 以mm为单位，实际球度S结果与单位无关 %%%%%%%%%%%%%%%%%%%%%%%%%
Organoids_Volume_mm=Organoids_Volume*(0.005^3);    % 类器官体积
Organoids_Surface_mm= Organoids_Surface*(0.005^2); % 类器官表面积
Cell_Volume_mm= Cell_Volume*(0.005^3);             % 类器官实体部分体积
% 球度计算:表达式2：Sphericity=d/a；（s处于0-1之间）         S：sphericity 
% d与颗粒同体积球表面积； 先求r，再求S：V=(4/3)πr^3   S=4π r^2
% a颗粒实际表面积 Organoids_Surface 

pi=3.1415926;
equ_r=(0.75*Organoids_Volume/pi).^(1/3);            %等效半径
d= 4*pi*(equ_r.^2);                                 %同体积球表面积
Sphericity =d./Organoids_Surface;                   %球度sphericity 

% %算法2 ：球度计算表达式1：Sphericity=π^(1/3)*(6*V)^(2/3)/SA
% pi=3.1415926;
% Sphericity=(pi.^(1/3)*(6*Organoids_volume_mm).^(2/3))./Organoids_Surface_mm;
%% 前10个类器官量化参数
% Sphericity(1:10)
% Organoids_Volume_mm(1:10)
% Organoids_Surface_mm(1:10)
% Cell_volume_mm(1:10)
% Data_100_1(152,397,8)