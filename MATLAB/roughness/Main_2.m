clc
clear

% 总文件所在路径
LOOP = ["X:/sambashare/Measure/Data/FXN/20230701",...
    "X:/sambashare/Measure/Data/FXN/20230703"];

for i=1:length(LOOP)
    % 分割结果 .Mat 文件所在路径
    SegPath = strcat(LOOP(i), "/seg");
    % Undersample 数据所在路径
    UnderSamplePath = strcat(LOOP(i), "/excel");
    % 粗糙度 Excel 文件保存路径
    SavePath = strcat(LOOP(i), "/roughness");

    % 批量处理
    SegList = dir(strcat(SegPath, "/*.mat"));
    for n=1:length(SegList)
        
        % 生成每个三维数据的路径 
        name = SegList(n).name(1 : end-4);
        ExcelName = strcat(name, '.xlsx');
        SegName = strcat(name, '.mat');
        ExcelPath = fullfile(SavePath, ExcelName);
        Seg_SamplePath = fullfile(SegPath, SegName);
        UnderSampleDataPath = fullfile(UnderSamplePath, ExcelName);

        % 读取数据
        Data_Fill_Filt = load(Seg_SamplePath).Data_Fill_Filt;
        
        % 读取降采样Excel
        data_undersample = readtable(UnderSampleDataPath);

        % 获得聚类信息和索引信息
        Cluster = data_undersample.Cluster;
        Index = data_undersample.Index;

        % 获得cluster=3和cluster=2两类的Index
        id = find((Cluster == 2) | (Cluster == 3));
        Index = Index(id);
        Cluster = Cluster(id);

        % 计算粗糙度
        Roughness = roughness_func2(Data_Fill_Filt, Index);
        Roughness = Roughness';
        
        % 保存为 Excel 表格
        T = table(Index, Roughness);
        writetable(T,ExcelPath,'WriteVariableNames',true,'Sheet',1,'Range','A1');
        fprintf('[%d/%d] %s Complete!\n', n, length(SegList), name)
    end
end