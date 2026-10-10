clc
clear
% 文件所在路径
LOOP = "X:/sambashare/Measure/GT/C7/20230701/3";

for i=1:length(LOOP)
    % Mat 文件所在路径
    SegPath = strcat(LOOP(i), "/seg");
    % Excel 文件保存路径
    SavePath = strcat(LOOP(i), "/excel");

    % 批量处理
    SegList = dir(strcat(SegPath, "/*.mat"));
    for n=1:length(SegList)
        
        % 生成每个三维数据的路径 
        name = SegList(n).name(1 : end-4);
        ExcelName = strcat(name, '.xlsx');
        SegName = strcat(name, '.mat');
        ExcelPath = fullfile(SavePath, ExcelName);
        Seg_SamplePath = fullfile(SegPath, SegName);

        % 读取分割数据
        load(Seg_SamplePath);
        
        % % 进行闭操作
        % se = strel('sphere', 1);
        % Data_Seg = imclose(Data_Seg, se);
        % 
        % % 孔洞填充    
        % Data_Fill = zeros(512,800,800);
        % for j=1:800   
        %     slice = Data_Seg(:,:,j);                                                          
        %     img_fill = imfill(slice,'holes');   
        %     Data_Fill(:,:,j) = img_fill;          
        % end
        
        Data_Fill = Data_Seg;

        % 执行量化程序
        Measure_Batch
        
        % 保存为 Excel 表格
        Index = (1:k)';

        T = table(Index, Organoids_Volume,Organoids_Volume_Fill, Organoids_Surface, Cavity_Volume, CavityNum, CavityVolumeMax, CavityVolumeMin, LongAxis, ShortAxis, Wall_Thickness, Sphericity);
        writetable(T,ExcelPath,'WriteVariableNames',true,'Sheet',1,'Range','A1');
        fprintf('[%d/%d] %s Complete!\n', n, length(SegList), name)

        % 清除工作区内变量
        clearvars -except SegPath SavePath z_size y_size x_size SegList LOOP
    end
end
