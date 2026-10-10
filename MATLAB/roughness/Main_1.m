clc
clear

% 总文件所在路径
LOOP = ["X:/sambashare/Measure/Data/GC032-P5/20241101",...
    "X:/sambashare/Measure/Data/GC032-P5/20241105"];

Num_Analysis = 5;
for i=1:length(LOOP)
    % 分割结果 .Mat 文件所在路径
    SegPath = strcat(LOOP(i), "/seg_filt");
    % Undersample 数据所在路径
    UnderSamplePath = strcat(LOOP(i), "/excel");
    % 粗糙度 Excel 文件保存路径
    SavePath = strcat(LOOP(i), "/roughness");

    % 批量处理
    SegList = dir(strcat(SegPath, "/*.mat"));

    name_list = strings(length(SegList),1);
    Roughness_list = zeros(length(SegList),1);

    ExcelPath = fullfile(SavePath, 'Roughness.xlsx');

    for n=1:length(SegList)
        % 生成每个三维数据的路径 
        name = SegList(n).name(1 : end-4);
        ExcelName = strcat(name, '.xlsx');
        SegName = strcat(name, '.mat');
        Seg_SamplePath = fullfile(SegPath, SegName);
        UnderSampleDataPath = fullfile(UnderSamplePath, ExcelName);

        % 读取数据
        Data_Fill_Filt = load(Seg_SamplePath).Data_Fill_Filt;
        
        % 读取降采样Excel
        data_undersample = readtable(UnderSampleDataPath);

        % 计算粗糙度
        Roughness = roughness_func1(Data_Fill_Filt, Num_Analysis);
        Roughness = mean(Roughness);
        
        name_list(n) = name;
        Roughness_list(n) = Roughness;
        fprintf('[%d/%d] %s Complete!\n', n, length(SegList), name)
    end

    % 保存为 Excel 表格
    T = table(name_list, Roughness_list);
    writetable(T,ExcelPath,'WriteVariableNames',true,'Sheet',1,'Range','A1');
end