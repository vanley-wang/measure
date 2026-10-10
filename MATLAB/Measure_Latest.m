clc;clear;
tic
%% Read data
% Data path
SegPath = 'C:/Data/20230701/Organoids/0701_NC_F2_Seg.raw';
LbPath = 'C:/Data/20230701/Organoids/0701_NC_F2_Seg.lb';
Excel_name = '0701_NC_F2.xlsx';

z_size = 512;
x_size = 800;
y_size = 800;

% Seg 数据
seg = fopen(SegPath, 'rb');
for i=1:800
    slice = fread(seg,[z_size, x_size],'uint8');
    Data_Seg(:,:,i) = slice;
end
fclose(seg);

% Label 数据
label = fopen(LbPath, 'rb');
for i=1:800
    slice = fread(label,[z_size, x_size],'uint16');
    Data_Fill(:,:,i) = slice;
end
fclose(label);

% Seg 与 Label 点乘，获得 Seg 的标签矩阵
X = zeros(512, 800, 800);
for i = 1:800
    seg_slice = Data_Seg(:,:,i);
    label_slice = Data_Fill(:,:,i);
    X(:,:,i) = seg_slice .* label_slice;
end

% Calculate organoids surface
se = strel('cube',3);
erodedBW = imerode(Data_Fill, se);
Data_Edge = imsubtract(Data_Fill, erodedBW);
clear erodedBW

% for i= 2:size_y-1
%     i
%     for j=2:size_x-1
%         for k=2:size_z-1
%           Temp_6=Data_Fill(k-1:k+1,j-1:j+1,i-1:i+1);              
%           Temp_R=(6-Temp_6(2,2,1)-Temp_6(2,2,3)-Temp_6(1,2,2)-Temp_6(2,1,2)-Temp_6(2,3,2)-Temp_6(3,2,2))*Temp_6(2,2,2);
%           Data_Edge(k,j,i)=Temp_R;                           
%         end
%     end
%  end
% clear Temp_6 Temp_R i j k

% Data_Seg
stats_area_seg = regionprops(X, 'Area');
stats_area_seg = cell2mat(struct2cell(stats_area_seg)); 
stats_index_seg = regionprops(X, 'PixelIdxLis');
% index_cell_seg = struct2cell(stats_index_seg);

% Data_Fill
stats_area_fill = regionprops(Data_Fill, 'Area');
stats_area_fill = cell2mat(struct2cell(stats_area_fill)); 
stats_index_fill = regionprops(Data_Fill, 'PixelIdxLis');
% index_cell_fill = struct2cell(stats_index_fill);
toc
% Analysis number
Num_Analysis = length(stats_area_fill);
tic
for j = 1:Num_Analysis
    j
    Data_Edge_ROI1=zeros(512,800,800);
    
    Index_Temp = stats_index_fill(j).PixelIdxList;

    for i=1:length(Index_Temp)
        
        Data_Edge_ROI1(Index_Temp(i)) = Data_Edge(Index_Temp(i));
    
    end
    
    Organoids_Surface(j)=sum(sum(sum(Data_Edge_ROI1)));
end
clear Index_Temp Data_Edge_ROI1
toc
%% Calculate cavity number
tic
Cavity_Num = zeros(1, Num_Analysis);
id = find(stats_area_seg~=stats_area_fill);
for i = 1:length(id)
    i
    Volume_Temp = stats_area_fill(id(i));
    Data_Seg_Temp = zeros(512, 800, 800);
    Data_Fill_Temp = zeros(512, 800, 800);
    Pixel_Temp = stats_index_fill(id(i)).PixelIdxList;
    for j = 1:length(Pixel_Temp)
        Data_Seg_Temp(Pixel_Temp(j)) = X(Pixel_Temp(j));
        Data_Fill_Temp(Pixel_Temp(j)) = Data_Fill(Pixel_Temp(j));
    end
    Data_Seg_Cavity = imsubtract(Data_Fill_Temp, Data_Seg_Temp);
    CC = bwconncomp(Data_Seg_Cavity);
    numPixels = cellfun(@numel,CC.PixelIdxList);
    Temp_Cavity_Num = 0;
    for k = 1:length(numPixels)
        if numPixels(k)/Volume_Temp > 0.01
            Temp_Cavity_Num = Temp_Cavity_Num + 1;
        end
    end
    Cavity_Num(id(i)) = Temp_Cavity_Num;
%     Cavity_Num_Ignore(i) = CC.NumObjects - Temp_Cavity_Num;
end
clear Volume_Temp Data_Seg_Temp Data_Fill_Temp Pixel_Seg_Temp Pixel_Fill_Temp Data_Seg_Cavity CC numPixels Temp_Cavity_Num 
toc

%% Calculate organoids wall thickness
tic
equ_r = (0.75*stats_area_fill/pi).^(1/3); 
equ_r_h = (0.75*(stats_area_fill-stats_area_seg)/pi).^(1/3); 
Wall_Thickness = abs(equ_r-equ_r_h);

%% Calculate organoids cavity volume
Cavity_Volume = zeros(1,Num_Analysis);
for i=1:Num_Analysis
    Cavity_Volume(i) = Organoids_Volume_Fill(i) - Organoids_Volume(i);
end

%% Calculate axes
stats_area_Box = regionprops(Data_Fill, 'BoundingBox');
stats_area_Box = cell2mat(struct2cell(stats_area_Box)); 
stats_area_Box = reshape(stats_area_Box, [6, Num_Analysis]);
for i=1:Num_Analysis
    stats_area_LongAxis(i)=(stats_area_Box(4,i)^2+stats_area_Box(5,i)^2+stats_area_Box(6,i)^2)^0.5;
    stats_area_ShortAxis(i)=min(stats_area_Box(4:6,i));
end

%% Measurement
% Organoids_Volume_mm = Organoids_Volume_Fill*(0.005^3);
% Organoids_Surface_mm = Organoids_Surface*(0.005^2);
% Cell_Volume_mm = Organoids_Volume*(0.005^3);          
% Thickness_mm = Wall_Thickness*0.005;

% Sphericity
pi = 3.1415926;
d = 4*pi*(equ_r.^2);                     
Sphericity = d./Organoids_Surface;

%% Data save
% Save to Excel
% Transpose
Index = (1:Num_Analysis);
Index = transpose(Index);
Organoids_Volume = transpose(Organoids_Volume);
Organoids_Surface = transpose(Organoids_Surface);
Cavity_Volume = transpose(Cavity_Volume);
Cavity_Num = transpose(Cavity_Num);
Wall_Thickness = transpose(Wall_Thickness);
Sphericity = transpose(Sphericity);
stats_area_LongAxis = transpose(stats_area_LongAxis);
stats_area_ShortAxis = transpose(stats_area_ShortAxis);
% Cavity_Num_Ignore = transpose(Cavity_Num_Ignore);

% Create table
 T = table(Index, Organoids_Volume, Organoids_Surface,...
    Cavity_Volume, Cavity_Num, Wall_Thickness, Sphericity,...
    stats_area_LongAxis, stats_area_ShortAxis);
writetable(T,Excel_name,'WriteVariableNames',true,'Sheet',1,'Range','A1');
toc
