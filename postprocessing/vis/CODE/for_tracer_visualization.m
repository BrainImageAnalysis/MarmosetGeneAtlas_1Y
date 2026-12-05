addpath('/home/username/shimogori/shimogori_adult/postprocessing/vis/FROM_HENRIK/ISH_volumerendering/');

%%
tracer  = niftiread('/disk/skibbe/nextcloud/BIA/Henrik/Marmonet/BMCR_tracer/BMCR_img_data/A8aV-R01_0057-TT36/3D_stacks_small/anterograde_tracer_signal_normalized.nii.gz');
%tracer  = niftiread('/disk/skibbe/nextcloud/BIA/Henrik/Marmonet/BMCR_tracer/BMCR_img_data/AcbSh-R01_0103-TT74/3D_stacks_small/anterograde_tracer_signal_normalized.nii.gz');
region_mask = niftiread('/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/REGION_MASKS/substantianigra_striatum2.nii.gz');
%region_mask = niftiread('/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/cd_put_sn_gp_th.nii.gz');

th = niftiread('/disk/charissa/PROCESSED/BMCR_aligned/TH_1Y_383-1_y.nii.gz');
calb2 = niftiread('/disk/charissa/PROCESSED/BMCR_aligned/CALB2_1Y_383-5_y.nii.gz');
pvalb = niftiread('/disk/charissa/PROCESSED/BMCR_aligned/PVALB_1Y_383-4_y.nii.gz');
drd1 = niftiread('/disk/charissa/PROCESSED/BMCR_aligned/DRD1_1Y_369-1_y.nii.gz');
slc6a3 = niftiread('/disk/charissa/PROCESSED/BMCR_aligned/SLC6A3_1Y_391-2_y.nii.gz');
% TH_1Y_383-1_y.nii.gz, DDC_1Y_472-2_y.nii.gz, DRD1_1Y_369-1_y.nii.gz, PDE10A_1Y_329-7_y.nii.gz, SLC6A3_1Y_391-2_y.nii.gz
bace1 = niftiread('/disk/charissa/PROCESSED/BMCR_aligned/BACE1_1Y_514-3_y.nii.gz');
apba1 = niftiread('/disk/charissa/PROCESSED/BMCR_aligned/APBA1_1Y_469-9_y.nii.gz');
reln = niftiread('/disk/charissa/PROCESSED/BMCR_aligned/RELN_1Y_452-12_y.nii.gz');

btbd3 = niftiread('/disk/charissa/PROCESSED/BMCR_aligned/BTBD3_1Y_369-10_y.nii.gz');
nr4a2 = niftiread('/disk/charissa/PROCESSED/BMCR_aligned/NR4A2_1Y_469-4_y.nii.gz');
cplx3 = niftiread('/disk/charissa/PROCESSED/BMCR_aligned/CPLX3_1Y_447-7_y.nii.gz');


brain = niftiread('/disk/charissa/ISH_reg_pipeline/ref/gene_avg_sym_2024_resliced_mask2.nii.gz');

tracer = double(tracer);
tracer = tracer/max(tracer,[] ,'all');

%%  bmcr template

bmcr = niftiread('/disk/charissa/ISH_reg_pipeline/ref/new_ref_bl_inverted.nii');
bmcr = bmcr/max(bmcr,[],'all')*255;
h = volshow(bmcr)
viewer = h.Parent;
viewer.BackgroundColor="white";
viewer.BackgroundGradient="off";

B = bwperim(brain)*255;

% Make the perimeter (B) more transparent
if False:
    alpha_data = zeros(size(bmcr, 1), size(bmcr, 2), size(bmcr, 3));  % Default AlphaData
    % Reduce the transparency of B (set lower alpha values for the perimeter)
    alpha_data(B > 0) = 0.2;  % Set alpha for B (0.2 makes it more transparent)
    alpha_data(bmcr>0) = 0.7;
    h.AlphaData = alpha_data;

% or

V = zeros([size(bmcr), 3]);
V(:,:,:,2) = bmcr;
V(:,:,:,3) = bmcr;  
V(:,:,:,1) = bmcr; 
B = bwperim(brain)*255;
V(:,:,:,3) = V(:,:,:,3);% + B*0.5; 
V(:,:,:,2) = V(:,:,:,2);% + B*0.5; 
V(:,:,:,1) = V(:,:,:,1)+ B*0.5; 


h = volshow(V);
viewer = h.Parent;
viewer.BackgroundColor="white";
viewer.BackgroundGradient="off";

save_viewer_settings(viewer,'/home/username/shimogori/shimogori_adult/postprocessing/vis/bmcr_template_view.mat')
frame = getframe(viewer.Parent);
imwrite(frame.cdata, '/home/username/shimogori/shimogori_adult/postprocessing/vis/bmcr_template_view.png');


%% show the region_mask
h = volshow(region_mask, 'Colormap', parula(3))
viewer = h.Parent;
viewer.BackgroundColor="white";
viewer.BackgroundGradient="off";

B = bwperim(brain)*255;

% Make the perimeter (B) more transparent
alpha_data = zeros(size(region_mask, 1), size(region_mask, 2), size(region_mask, 3));  % Default AlphaData
% Reduce the transparency of B (set lower alpha values for the perimeter)
alpha_data(B > 0) = 0.02;  % Set alpha for B (0.2 makes it more transparent)
alpha_data(region_mask>0) = 0.7;
h.AlphaData = alpha_data;


load_viewer_settings(viewer, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/anterior_view.mat');
frame = getframe(viewer.Parent);
imwrite(frame.cdata, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/substantianigra_striatum2_anterior.png');

% ventral view
load_viewer_settings(viewer, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/ventral_view.mat');
frame = getframe(viewer.Parent);
imwrite(frame.cdata, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/substantianigra_striatum2_ventral.png');

% medial view
load_viewer_settings(viewer, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/medial_view.mat');
frame = getframe(viewer.Parent);
imwrite(frame.cdata, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/substantianigra_striatum2_medial.png');



%% WITH POSITIVE VOXELS  try with TH
if false
    tracer1  = niftiread('/disk/skibbe/nextcloud/BIA/Henrik/Marmonet/BMCR_tracer/BMCR_img_data/A8aV-R01_0057-TT36/3D_stacks_small/anterograde_tracer_positive_voxels.nii.gz');
    tracer2  = niftiread('/disk/skibbe/nextcloud/BIA/Henrik/Marmonet/BMCR_tracer/BMCR_img_data/A8aD-R01_0048-TT31/3D_stacks_small/anterograde_tracer_positive_voxels.nii.gz');
    
    tracer1 = double(tracer1);  
    tracer2 = double(tracer2);  
    tracer1 = tracer1/max(tracer1,[] ,'all');
    tracer2 = tracer2/max(tracer2,[] ,'all');
    
    brain = brain/max(brain,[] ,'all');
    
    
    % create an RGB volume
    V = zeros([size(tracer1), 3]);
    V(:,:,:,2) = tracer2;
    V(:,:,:,3) = th;  
    V(:,:,:,1) = tracer1; % red 
    B = bwperim(brain);
    V(:,:,:,3) = V(:,:,:,3) + B*0.1; 
    V(:,:,:,2) = V(:,:,:,2) + B*0.1; 
    V(:,:,:,1) = V(:,:,:,1) + B*0.1; 
    V = min(V, 1);  % Ensure values stay within [0, 1]
    
    h = volshow(V);
    viewer = h.Parent;
    viewer.BackgroundColor="white";
    viewer.BackgroundGradient="off";
end

%% FULL COMBO

tracer1  = niftiread('/disk/skibbe/nextcloud/BIA/Henrik/Marmonet/BMCR_tracer/BMCR_img_data/A8aV-R01_0057-TT36/3D_stacks_small/anterograde_tracer_positive_voxels.nii.gz');
tracer2  = niftiread('/disk/skibbe/nextcloud/BIA/Henrik/Marmonet/BMCR_tracer/BMCR_img_data/A8aD-R01_0048-TT31/3D_stacks_small/anterograde_tracer_positive_voxels.nii.gz');

%tracer1 = uint8(tracer1);    % single
%tracer2 = uint8(tracer2);  
%tracer1 = tracer1/max(tracer1,[] ,'all');
%tracer2 = tracer2/max(tracer2,[] ,'all');

brain = brain/max(brain,[] ,'all');
calb2_sub = repmat(calb2,1);
calb2_sub(region_mask<1) = 0;
pvalb_sub = repmat(pvalb,1);
pvalb_sub(region_mask<1) = 0;
%pvalb_sub = pvalb_sub/max(pvalb_sub,[],'all');
drd1_sub = repmat(drd1,1);
drd1_sub(region_mask<1) = 0;
slc6a3_sub = repmat(slc6a3,1);
%slc6a3_sub = slc6a3_sub/max(slc6a3_sub,[],'all');
slc6a3_sub(region_mask<1) = 0;
th_sub = repmat(th,1);
th_sub(region_mask<1) = 0;


% create an RGB volume, for 3 channels
V = zeros([size(tracer1), 3]);
V(:,:,:,2) = slc6a3_sub;
V(:,:,:,3) = drd1_sub;  
V(:,:,:,1) = tracer1; 
B = bwperim(brain)*255;
V(:,:,:,3) = V(:,:,:,3) + B*0.05; 
V(:,:,:,2) = V(:,:,:,2) + B*0.05; 
V(:,:,:,1) = V(:,:,:,1) + B*0.05; 
V(tracer1>0 & slc6a3_sub>0) = 65535;
%V(tracer1>0 & pvalb_sub>0) = 65535;
V(tracer1>0 & drd1_sub>0) = 65535;

h = volshow(V);
viewer = h.Parent;
viewer.BackgroundColor="white";
viewer.BackgroundGradient="off";

load_viewer_settings(viewer, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/anterior_view.mat');
%save_viewer_settings(viewer,'/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/anterior_view.mat')
frame = getframe(viewer.Parent);
imwrite(frame.cdata, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/drd1_slc6a3_tracer_anterior.png');

% ventral view
load_viewer_settings(viewer, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/ventral_view.mat');
%save_viewer_settings(viewer,'/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/ventral_view.mat')
frame = getframe(viewer.Parent);
imwrite(frame.cdata, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/drd1_slc6a3_tracer_ventral.png');

% medial view
%viewer.CameraPosition=single([1.8176717e+02,6.2098297e+02,1.6670428e+02]);
load_viewer_settings(viewer, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/medial_view.mat');
%save_viewer_settings(viewer,'/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/medial_view.mat');
frame = getframe(viewer.Parent);
imwrite(frame.cdata, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/drd1_slc6a3_tracer_medial.png');


% create an RGB volume, for 3 channels
V = zeros([size(tracer1), 3]);
V(:,:,:,2) = slc6a3_sub;
V(:,:,:,3) = drd1_sub;  
V(:,:,:,1) = tracer1; 
B = bwperim(brain)*255;
V(:,:,:,3) = V(:,:,:,3) + B*0.07; 
V(:,:,:,2) = V(:,:,:,2) + B*0.07; 
V(:,:,:,1) = V(:,:,:,1) + B*0.07; 
V(tracer1>0 & slc6a3_sub>0) = 65535;
%V(tracer1>0 & pvalb_sub>0) = 65535;
V(tracer1>0 & drd1_sub>0) = 65535;

h = volshow(V);
viewer = h.Parent;
viewer.BackgroundColor="white";
viewer.BackgroundGradient="off";


% macro view, ventral
%save_viewer_settings(viewer,'/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/drd1_slc6a3_tracer_ventral_macro_view.mat');
load_viewer_settings(viewer,'/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/drd1_slc6a3_tracer_ventral_macro_view.mat');
frame = getframe(viewer.Parent);
imwrite(frame.cdata, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/drd1_slc6a3_tracer_ventral_macro.png');


%% show region mask with tracer

% create an RGB volume, for 3 channels
V = zeros([size(tracer), 3]);
V(:,:,:,2) = region_mask;
V(:,:,:,3) = region_mask;  
V(:,:,:,1) = tracer*255; 
B = bwperim(brain)*255;
V(:,:,:,3) = V(:,:,:,3) + B*0.05; 
V(:,:,:,2) = V(:,:,:,2) + B*0.05; 
V(:,:,:,1) = V(:,:,:,1) + B*0.05; 
V(tracer>0 & region_mask>0) = 65535;


h = volshow(V);
viewer = h.Parent;
viewer.BackgroundColor="white";
viewer.BackgroundGradient="off";%% show region mask with tracer


%%  layer specific
% create an RGB volume, for 3 channels
V = zeros([size(tracer1), 3]);
V(:,:,:,2) = nr4a2;
V(:,:,:,3) = btbd3;  
V(:,:,:,1) = cplx3; 
B = bwperim(brain)*255;
V(:,:,:,3) = V(:,:,:,3) + B*0.05; 
V(:,:,:,2) = V(:,:,:,2) + B*0.05; 
V(:,:,:,1) = V(:,:,:,1) + B*0.05; 

h = volshow(V);
viewer = h.Parent;
viewer.BackgroundColor="white";
viewer.BackgroundGradient="off";

Adata = zeros(size(reln));
Adata(btbd3) = 0.2
Adata(nr4a2) = 0.05
Adata(cplx3) = 0.3
Adata(btbd3 > 120 & nr4a2 > 120) = 0.7;
Adata(btbd3 > 120 & cplx3 > 120) = 0.7;
Adata(apba1 > 120 & nr4a2 > 120) = 0.7;
h.AlphaData = Adata;


%%  COMBO 2 CHANNELS

% drd1 and tracer
V = zeros([size(tracer1), 3]);
V(:,:,:,3) = drd1_sub;

V(:,:,:,1) = tracer1; 
B = bwperim(brain)*255;
V(:,:,:,3) = V(:,:,:,3) + B*0.3; 
V(:,:,:,1) = V(:,:,:,1) + B*0.3; 
V(tracer1>0 & drd1_sub>0) = 65535;

h = volshow(V);
viewer = h.Parent;
viewer.BackgroundColor="white";
viewer.BackgroundGradient="off";

% anterior view
%viewer.CameraPosition=single([1.0499543e+03,2.7525198e+02,-81.3529816]);
load_viewer_settings(viewer, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/anterior_view.mat');
%save_viewer_settings(viewer,'/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/anterior_view.mat')
frame = getframe(viewer.Parent);
imwrite(frame.cdata, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/drd1_tracer_anterior.png');

% ventral view
load_viewer_settings(viewer, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/ventral_view.mat');
%save_viewer_settings(viewer,'/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/ventral_view.mat')
frame = getframe(viewer.Parent);
imwrite(frame.cdata, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/drd1_tracer_ventral.png');

% medial view
%viewer.CameraPosition=single([1.8176717e+02,6.2098297e+02,1.6670428e+02]);
load_viewer_settings(viewer, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/medial_view.mat');
%save_viewer_settings(viewer,'/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/medial_view.mat');
frame = getframe(viewer.Parent);
imwrite(frame.cdata, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/drd1_tracer_medial.png');

% macro view, ventral
load_viewer_settings(viewer,'/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/drd1_tracer_ventral_macro_view.mat');
%save_viewer_settings(viewer,'/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/ventral_macro_view.mat');
frame = getframe(viewer.Parent);
imwrite(frame.cdata, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/drd1_tracer_ventral_macro.png');

%%



%  slc6a3 and tracer
V = zeros([size(tracer1), 3]);
V(:,:,:,2) = slc6a3_sub; 
V(:,:,:,1) = tracer1; 
B = bwperim(brain)*255;
%V(:,:,:,3) = (V(:,:,:,2)+V(:,:,:,1))/2 + B*0.1; 
V(:,:,:,2) = V(:,:,:,2) + B*0.05; 
V(:,:,:,1) = V(:,:,:,1) + B*0.05; 
V(tracer1>0 & slc6a3_sub>0) = 65535;
%V(tracer1>0 & slc6a3_sub>0) = max(tracer1, [], 'all');
%V(slc6a3_sub>0 & drd1_sub>0) = max(tracer1, [], 'all');%max(max(slc6a3_sub,[],'all'), max(drd1_sub,[],'all'));
%V = min(V, 1);  % Ensure values stay within [0, 1]

h = volshow(V);
viewer = h.Parent;
viewer.BackgroundColor="white";
viewer.BackgroundGradient="off";

load_viewer_settings(viewer, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/anterior_view.mat');
frame = getframe(viewer.Parent);
imwrite(frame.cdata, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/slc6a3_tracer_anterior.png');

% ventral view
load_viewer_settings(viewer, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/ventral_view.mat');
frame = getframe(viewer.Parent);
imwrite(frame.cdata, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/slc6a3_tracer_ventral.png');

% medial view
%viewer.CameraPosition=single([1.8176717e+02,6.2098297e+02,1.6670428e+02]);
load_viewer_settings(viewer, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/medial_view.mat');
frame = getframe(viewer.Parent);
imwrite(frame.cdata, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/slc6a3_tracer_medial.png');

% macro view, ventral
load_viewer_settings(viewer,'/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/slc6a3_tracer_ventral_macro_view.mat');
%save_viewer_settings(viewer,'/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/slc6a3_tracer_ventral_macro_view.mat');
frame = getframe(viewer.Parent);
imwrite(frame.cdata, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/slc6a3_tracer_ventral_macro.png');





%  slc6a3 and drd1
V = zeros([size(tracer1), 3]);
V(:,:,:,2) = slc6a3_sub; 
V(:,:,:,3) = drd1_sub; 
B = bwperim(brain)*255;
V(:,:,:,2) = V(:,:,:,2) + B*0.05; 
V(:,:,:,3) = V(:,:,:,3) + B*0.05; 
V(drd1_sub>0 & slc6a3_sub>0) = 255;
%V(tracer1>0 & slc6a3_sub>0) = max(tracer1, [], 'all');
%V(slc6a3_sub>0 & drd1_sub>0) = max(tracer1, [], 'all');%max(max(slc6a3_sub,[],'all'), max(drd1_sub,[],'all'));
%V = min(V, 1);  % Ensure values stay within [0, 1]

h = volshow(V);
viewer = h.Parent;
viewer.BackgroundColor="white";
viewer.BackgroundGradient="off";

load_viewer_settings(viewer, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/anterior_view.mat');
frame = getframe(viewer.Parent);
imwrite(frame.cdata, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/slc6a3_drd1_anterior.png');

% ventral view
load_viewer_settings(viewer, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/ventral_view.mat');
frame = getframe(viewer.Parent);
imwrite(frame.cdata, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/slc6a3_drd1_ventral.png');

% medial view
%viewer.CameraPosition=single([1.8176717e+02,6.2098297e+02,1.6670428e+02]);
load_viewer_settings(viewer, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/medial_view.mat');
frame = getframe(viewer.Parent);
imwrite(frame.cdata, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/slc6a3_drd1_medial.png');


%%


% initialize AlphaData with full transparency
%Adata = zeros(size(tracer));
% make V2 semi-transparent, but only where V1 is not present
%Adata(seg2 > 200 & seg1 > 200) = 0.8;
%Adata(seg2 > 0 & seg1 == 0) = 0.01;
% ensure V1 remains fully opaque
%Adata(tracer > 0) = .5;
%Adata(seg3 > 0) = .5;
%Adata(tracer > 0 & seg3 > 0) = 0.8;

%viewer = viewer3d(BackgroundColor="white", ...
%    GradientColor=[0.5 0.5 0.5],Lighting="on")



if false
    brain = 1-brain;
    b = volshow(brain);
    b.AlphaData = ones(size(brain))*0.01;
end

if false
    % Create sample 3D data
    data1 = rand(20, 20, 20);  % First volume
    data2 = rand(20, 20, 20);  % Second volume
    
    % Create a figure
    figure;
    
    % Show the first volume
    h1 = volshow(data1);
    % Set the transparency for the first volume
    h1.AlphaData = 0.5 * ones(size(data1));  % Adjust alpha for volume 
end

