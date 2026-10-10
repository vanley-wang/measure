function [roughness] = roughness_func1(Data_Seg, Number_Analysis)
    
Data_Fill = Data_Seg;
    % 获得类器官列表
    FF = bwlabeln(Data_Fill);
    Volume = regionprops(FF,'Area');
    Volume = cell2mat(struct2cell(Volume));
    Fill_Pixel_list = regionprops(FF,'PixelIdxList');
    clear FF
    
    % 按照所需计算粗糙度的类器官数量，获得它们的Index
    Index = zeros(Number_Analysis,1);
    
    % 将类器官按照体积进行降序排列
    Volume_descend = sort(Volume,'descend');
    for i = 1:Number_Analysis
        Index(i) = find(Volume == Volume_descend(i));
    end
    clear i volume Volume_descend
    
    % 对选取的类器官分别进行处理
    roughness = zeros(1,Number_Analysis);
    for j = 1:length(Index)
        Data_Fill_ROI = zeros(512,800,800);
        Index_Temp = Fill_Pixel_list(Index(j)).PixelIdxList;
        for i = 1:length(Index_Temp)
            Data_Fill_ROI(Index_Temp(i)) = Data_Fill(Index_Temp(i));
        end
        clear i Index_Temp
        % 截取类器官所在三维空间，并获得其最长轴的长度
        Region = regionprops3(Data_Fill_ROI, 'Image');
        Region = Region.Image{1,1};
        Region_size = size(Region);
        objSize = max(Region_size);
        srcVol = Region;
        % 以类器官所在三维空间的最长轴为基准，创建一个立方体存放此类器官三维数据
        [rows,cols,deps] = size(srcVol);
        objVol = zeros([objSize,objSize,objSize],'logical');
        xAreas = (fix(objSize/2)-fix(rows/2)+1):(fix(objSize/2)+ceil(rows/2));
        yAreas = (fix(objSize/2)-fix(cols/2)+1):(fix(objSize/2)+ceil(cols/2));
        zAreas = (fix(objSize/2)-fix(deps/2)+1):(fix(objSize/2)+ceil(deps/2));
        objVol(xAreas, yAreas, zAreas) = srcVol; 
        clear Region Region_size objSize temp srcVol rows cols deps xAreas yAreas zAreas;
        
        % 粗糙度计算
        img_src_bin = objVol;
        [rows, ~, ~] = size(img_src_bin);
        src_psval = rh_GetPowerSpecVal(img_src_bin); % 获取功率
        % 计算原始数据的表面积
        % sum_val = 0.00;
        % for i = 1:rows
        %    t = img_src_bin(:,:,i);
        %    t2 = imfill(t,"holes");
        %    t2_edge = edge(t2,"canny");
        %    sum_val = sum_val + sum(t2_edge,'all');
        % end
        se = strel('sphere',3);
        erodedBW = imerode(Data_Fill, se);
        Data_Edge = xor(Data_Fill, erodedBW);
        EE = bwlabeln(Data_Edge);
        sum_val = regionprops3(EE,'Volume');
        sum_val = sum_val{1,1};
        fprintf("原图表面积=%f\n", sum_val);
        
        % 滤波
        n = 2;
        vol = zeros(1,250);
        psval = zeros(1,250);
        for it=1:250
            % fprintf("it=%d...\n", it);
            d = (it/1000.0) * rows;
            [img_bw3, cur_psval] = rh_ButWorFilter3(img_src_bin,'l',n,d);
            img_bw3_bin = imbinarize(img_bw3); % 二值化
            mat1 = img_src_bin;
            mat2 = img_bw3_bin;
            nonIntersecting = (mat1|mat2)-(mat1&mat2);
            % volshow(nonIntersecting);
            temp_volume = sum(nonIntersecting(:));
            vol(it) = temp_volume/sum_val;
            psval(it) = sum(cur_psval(:))/sum(src_psval(:));
        end
        
        obj_i = 100;
        dif_last_val = 100.0;
        for i=1:100
            dif_val = abs(psval(i)-0.95);
            if dif_val < dif_last_val
                dif_last_val = dif_val;
                obj_i = i;
            end
        end
        
        % 绘制示意图
        % plot(vol);hold on;
        % plot(psval);
        % xlabel('X轴:(0-0.1)*rows');
        % ylabel('Y轴:volume/area');
        % title('n=2,d=(0.0-0.1)*rows');
        % line(xlim, [0.90 0.90], 'Color', 'r', 'LineStyle', '--', 'LineWidth', 1);
        % % line([50 50], ylim, 'Color', 'r', 'LineStyle', '--', 'LineWidth', 1);
        % ylim([0.0, 5.0]);
        % line([obj_i obj_i], ylim, 'Color', 'r', 'LineStyle', '--', 'LineWidth', 1);
        % fprintf("vol=%.4f\n", vol(obj_i));

        d = (obj_i/1000.0) * rows;
        [img_bw3, ~] = rh_ButWorFilter3(img_src_bin,'l',n,d);
        img_bw3_bin = imbinarize(img_bw3); % 二值化
        mat1 = img_src_bin;
        mat2 = img_bw3_bin;
        nonIntersecting = (mat1|mat2)-(mat1&mat2);
        % volshow(nonIntersecting);
        temp_volume = sum(nonIntersecting(:));
        volume_filtered = sum(img_bw3_bin(:));
        equi_r = (3*volume_filtered/(4*pi)).^(1/3);
        sum_val = 4*pi*equi_r.^2;
        temp_roughness = temp_volume/sum_val;
        roughness(j) = round(temp_roughness, 4);
        % roughness(j) = round(vol(obj_i), 4);
    end
end