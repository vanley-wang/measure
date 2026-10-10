function [valx] = rh_GetAreaVal(matx)
    area_val=0;
    [~,~,dds] =size(matx);
    for i = 1:dds
        t = matx(:,:,i);
        t2 = imfill(t,"holes");
        t2_edge = edge(t2,"canny");
        area_val = area_val + sum(t2_edge,'all');
    end
    valx = area_val;
end