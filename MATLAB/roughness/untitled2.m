clc
clear

LOOP = "X:/sambashare/Measure/Data/FXN/20230701/C8";
for i=1:length(LOOP)
    % 分割结果 .Mat 文件所在路径
    SegPath = strcat(LOOP(i), "/seg_filt");
    % sample 数据所在路径
    SamplePath = strcat(LOOP(i), "/excel");
    % 粗糙度 Excel 文件保存路径
    SavePath = strcat(LOOP(i), "/roughness");

    % 批量处理
    SegList = dir(strcat(SegPath, "/*.mat"));

    for n=1:length(SegList)
        % 生成每个三维数据的路径 
        name = SegList(n).name(1 : end-4);
        ExcelName = strcat(name, '.xlsx');
        SegName = strcat(name, '.mat');
        Seg_SamplePath = fullfile(SegPath, SegName);
        SampleDataPath = fullfile(SamplePath, ExcelName);

        % 读取数据
        load(Seg_SamplePath);
        
        % 读取降采样Excel
        data_sample = readtable(SampleDataPath);
        
        % 获得聚类信息和索引信息
        Cluster = data_sample.Cluster;
        Index = data_sample.Index;

        % 获得cluster=0和cluster=2两类的Index
        id = find((Cluster == 0) | (Cluster == 2));
        Index = Index(id);
        Cluster = Cluster(id);

        % 计算粗糙度
        Roughness = roughness_func2(Data_Fill_Filt, Index);
        Roughness = Roughness';
        % Roughness = mean(Roughness);
        
        ExcelPath = fullfile(SavePath, sprintf('%s_roughness.xlsx',name));
        % 保存为 Excel 表格
        T = table(Index, Roughness, Cluster);
        writetable(T,ExcelPath,'WriteVariableNames',true,'Sheet',1,'Range','A1');
        fprintf('[%d/%d] %s Complete!\n', n, length(SegList), name)
    end
end