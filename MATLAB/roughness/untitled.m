clc
clear

LOOP = ["X:/sambashare/Measure/GT/C7/20230701/1",...
    "X:/sambashare/Measure/GT/C7/20230701/2",...
    "X:/sambashare/Measure/GT/C7/20230701/3",...
    "X:/sambashare/Measure/GT/C7/20230703/1",...
    "X:/sambashare/Measure/GT/C7/20230703/2",...
    "X:/sambashare/Measure/GT/C7/20230703/3"];
Num_Analysis = 1;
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
        SegName = strcat(name, '.mat');
        Seg_SamplePath = fullfile(SegPath, SegName);

        % 读取数据
        load(Seg_SamplePath);

        % 计算粗糙度
        Roughness = roughness_func1(Data_Seg, Num_Analysis);
        % Roughness = mean(Roughness);
        
        ExcelPath = fullfile(SavePath, sprintf('%s_roughness.xlsx',name));
        index = 1;
        % 保存为 Excel 表格
        T = table(index, Roughness');
        writetable(T,ExcelPath,'WriteVariableNames',true,'Sheet',1,'Range','A1');
        fprintf('[%d/%d] %s Complete!\n', n, length(SegList), name)
    end
end