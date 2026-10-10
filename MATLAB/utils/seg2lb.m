clc
clear

% Seg 文件所在路径
SegPath = 'X:/sambashare/Measure/Temp/FXN/0703/seg';
% Fill 文件保存路径
SavePath = 'X:/sambashare/Measure/Temp/FXN/0703/label';

% 文件格式
z_size = 512;
x_size = 800;
y_size = 800;

SegList = dir(SegPath);

for n =  1 : length(SegList)
    % 忽略文件目录
    if( isequal( SegList( n ).name, '.' )||...
        isequal( SegList( n ).name, '..'))
        continue;
    end
    
    % 生成每个三维数据的路径
    name = SegList(n).name(1 : end-4);
    SegName = strcat(name, '.raw');
    LabelName = strcat(name, '.lb');
    Seg_SamplePath = fullfile(SegPath, SegName);

    % 读取三维数据
    % 分割数据
    seg = fopen(Seg_SamplePath, 'rb');
    Data_Seg = fread(seg,z_size*x_size*y_size,'uint8');  
    fclose(seg);
    Data_Seg = reshape(Data_Seg,[x_size,z_size,y_size]);

    % 填充分割数据
    Data_Fill = zeros(800,512,800);
    for i = 1 : 800   
        img_seg = Data_Seg(:,:,i);                                                          
        img_fill = imfill(img_seg,'holes');   
        Data_Fill(:,:,i) = img_fill;          
    end
    
    % 膨胀腐蚀
    % se = strel('sphere',2);
    % Data_Fill = imdilate(Data_Fill, se);
    % Data_Fill = imerode(Data_Fill, se);

    % 保存label数据
    fid = fopen(fullfile(SavePath, LabelName), 'w');
    for i = 1 : 800
        data = Data_Fill(:,:,i);
        fwrite(fid, data, 'uint16');
    end
    disp(name);
end