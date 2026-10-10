function [ out_image ] = rh_ButWorFilter2(image, mold, n, d)
    [rows,cols] = size(image);
    fft3im = fftshift(fft2(double(image)));
    rows_range = floor(-cols/2):floor(cols/2)-1;
    cols_range = floor(-rows/2):floor(row/2)-1;
    [rowx, coly] = meshgrid(rows_range,cols_range);
    B = sqrt(2) - 1; % 定义巴特沃斯滤波器中的参数B
    Duv = sqrt(rowx.^2 + coly.^2); % 计算各点到图像中心的距离
    if mold == 'l'
        Huv = 1 ./ (1 + B * ((Duv ./ d).^(2 * n)));
    elseif mold == 'h'
        Huv = 1 ./ (1 + B * ((d ./ Duv).^(2 * n)));
    end
    out_spec_centre = fft3im.* Huv;
    out_spec = ifftshift(out_spec_centre);
    out = real(ifftn(out_spec));
    out = (out - min(out(:))) / (max(out(:))-min(out(:)));
    out_image = uint8(255*out);
end