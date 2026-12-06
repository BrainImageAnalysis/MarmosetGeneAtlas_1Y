% Volume renderings of the tracer signal, gene volumes, the region mask and the BMCR template (MATLAB, volshow).
%
% The script is divided into sections (%%). The first section loads the volumes that all other sections use.
% The sections "layer specific", "COMBO 2 CHANNELS" and "slc6a3 and tracer; slc6a3 and drd1" also use variables of
% the section "FULL COMBO" (tracer1, drd1_sub, slc6a3_sub).
%
% Reads (the paths are set in the code):
%   - anterograde tracer volumes of the cases A8aV-R01_0057-TT36 (normalized signal and positive voxels) and
%     A8aD-R01_0048-TT31 (positive voxels)
%   - gene volumes in BMCR space (folder BMCR_aligned, <GENE>_1Y_<marmoset>-<compartment>_y.nii.gz)
%   - the region mask substantianigra_striatum2.nii.gz, the brain mask gene_avg_sym_2024_resliced_mask2.nii.gz
%     and the template new_ref_bl_inverted.nii
%   - viewer settings *_view.mat in vis/TRACER/ (anterior, ventral, medial and ventral macro views)
% Writes: screenshots of the viewer (PNG) to vis/ and vis/TRACER/, and the viewer settings vis/bmcr_template_view.mat.
%
% save_viewer_settings and load_viewer_settings are not defined in this file. The first line adds the folder
% ISH_volumerendering to the MATLAB path.

addpath('/home/username/shimogori/shimogori_adult/postprocessing/vis/FROM_HENRIK/ISH_volumerendering/');

% Folders: set these to your own paths (each ends with '/')
processed_root = '/path/to/PROCESSED/';         % holds BMCR_aligned/ (gene volumes in BMCR space)
pipeline_root  = '/path/to/ISH_reg_pipeline/';  % holds ref/ (brain mask and template)
tracer_root    = '/path/to/BMCR_img_data/';     % tracer cases, <case>/3D_stacks_small/

%% Load the volumes
% Tracer signal (normalized) of case A8aV-R01_0057-TT36, and the region mask
tracer  = niftiread([tracer_root 'A8aV-R01_0057-TT36/3D_stacks_small/anterograde_tracer_signal_normalized.nii.gz']);
region_mask = niftiread('/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/REGION_MASKS/substantianigra_striatum2.nii.gz');

% Gene volumes in BMCR space
th = niftiread([processed_root 'BMCR_aligned/TH_1Y_383-1_y.nii.gz']);
calb2 = niftiread([processed_root 'BMCR_aligned/CALB2_1Y_383-5_y.nii.gz']);
pvalb = niftiread([processed_root 'BMCR_aligned/PVALB_1Y_383-4_y.nii.gz']);
drd1 = niftiread([processed_root 'BMCR_aligned/DRD1_1Y_369-1_y.nii.gz']);
slc6a3 = niftiread([processed_root 'BMCR_aligned/SLC6A3_1Y_391-2_y.nii.gz']);
bace1 = niftiread([processed_root 'BMCR_aligned/BACE1_1Y_514-3_y.nii.gz']);
apba1 = niftiread([processed_root 'BMCR_aligned/APBA1_1Y_469-9_y.nii.gz']);
reln = niftiread([processed_root 'BMCR_aligned/RELN_1Y_452-12_y.nii.gz']);

btbd3 = niftiread([processed_root 'BMCR_aligned/BTBD3_1Y_369-10_y.nii.gz']);
nr4a2 = niftiread([processed_root 'BMCR_aligned/NR4A2_1Y_469-4_y.nii.gz']);
cplx3 = niftiread([processed_root 'BMCR_aligned/CPLX3_1Y_447-7_y.nii.gz']);

% Brain mask
brain = niftiread([pipeline_root 'ref/gene_avg_sym_2024_resliced_mask2.nii.gz']);

% Scale the tracer signal to a maximum of 1
tracer = double(tracer);
tracer = tracer/max(tracer,[] ,'all');

%%  bmcr template

% Template scaled to a maximum of 255, shown alone
bmcr = niftiread([pipeline_root 'ref/new_ref_bl_inverted.nii']);
bmcr = bmcr/max(bmcr,[],'all')*255;
h = volshow(bmcr)
viewer = h.Parent;
viewer.BackgroundColor="white";
viewer.BackgroundGradient="off";

% Outline of the brain mask
B = bwperim(brain)*255;

% RGB volume: the template in all three channels, with the brain outline added to the red channel
V = zeros([size(bmcr), 3]);
V(:,:,:,2) = bmcr;
V(:,:,:,3) = bmcr;  
V(:,:,:,1) = bmcr; 
B = bwperim(brain)*255;
V(:,:,:,3) = V(:,:,:,3);
V(:,:,:,2) = V(:,:,:,2);
V(:,:,:,1) = V(:,:,:,1)+ B*0.5; 

h = volshow(V);
viewer = h.Parent;
viewer.BackgroundColor="white";
viewer.BackgroundGradient="off";

% Store the viewer settings and a screenshot
save_viewer_settings(viewer,'/home/username/shimogori/shimogori_adult/postprocessing/vis/bmcr_template_view.mat')
frame = getframe(viewer.Parent);
imwrite(frame.cdata, '/home/username/shimogori/shimogori_adult/postprocessing/vis/bmcr_template_view.png');

%% show the region_mask
h = volshow(region_mask, 'Colormap', parula(3))
viewer = h.Parent;
viewer.BackgroundColor="white";
viewer.BackgroundGradient="off";

B = bwperim(brain)*255;

% Opacity per voxel: 0.02 on the outline of the brain mask, 0.7 inside the region mask, 0 elsewhere
alpha_data = zeros(size(region_mask, 1), size(region_mask, 2), size(region_mask, 3));  % Default AlphaData
alpha_data(B > 0) = 0.02;  % Set alpha for B (0.2 makes it more transparent)
alpha_data(region_mask>0) = 0.7;
h.AlphaData = alpha_data;

% Screenshots from the stored views
% anterior view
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

%% FULL COMBO
% Tracer (positive voxels), slc6a3 and drd1 in one RGB volume

% Positive-voxel tracer volumes of two cases
tracer1  = niftiread([tracer_root 'A8aV-R01_0057-TT36/3D_stacks_small/anterograde_tracer_positive_voxels.nii.gz']);
tracer2  = niftiread([tracer_root 'A8aD-R01_0048-TT31/3D_stacks_small/anterograde_tracer_positive_voxels.nii.gz']);

% Brain mask scaled to a maximum of 1
brain = brain/max(brain,[] ,'all');
% Gene volumes restricted to the region mask (zero outside it)
calb2_sub = repmat(calb2,1);
calb2_sub(region_mask<1) = 0;
pvalb_sub = repmat(pvalb,1);
pvalb_sub(region_mask<1) = 0;
drd1_sub = repmat(drd1,1);
drd1_sub(region_mask<1) = 0;
slc6a3_sub = repmat(slc6a3,1);
slc6a3_sub(region_mask<1) = 0;
th_sub = repmat(th,1);
th_sub(region_mask<1) = 0;

% RGB volume: red = tracer, green = slc6a3, blue = drd1, plus the outline of the brain mask in all channels
V = zeros([size(tracer1), 3]);
V(:,:,:,2) = slc6a3_sub;
V(:,:,:,3) = drd1_sub;  
V(:,:,:,1) = tracer1; 
B = bwperim(brain)*255;
V(:,:,:,3) = V(:,:,:,3) + B*0.05; 
V(:,:,:,2) = V(:,:,:,2) + B*0.05; 
V(:,:,:,1) = V(:,:,:,1) + B*0.05; 
% Voxels positive in the tracer and in a gene are set to 65535.
% The 3D logical index addresses the first (red) channel.
V(tracer1>0 & slc6a3_sub>0) = 65535;
V(tracer1>0 & drd1_sub>0) = 65535;

h = volshow(V);
viewer = h.Parent;
viewer.BackgroundColor="white";
viewer.BackgroundGradient="off";

% anterior view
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
load_viewer_settings(viewer, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/medial_view.mat');
%save_viewer_settings(viewer,'/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/medial_view.mat');
frame = getframe(viewer.Parent);
imwrite(frame.cdata, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/drd1_slc6a3_tracer_medial.png');

% The same RGB volume with the outline of the brain mask weighted 0.07, for the macro view
V = zeros([size(tracer1), 3]);
V(:,:,:,2) = slc6a3_sub;
V(:,:,:,3) = drd1_sub;  
V(:,:,:,1) = tracer1; 
B = bwperim(brain)*255;
V(:,:,:,3) = V(:,:,:,3) + B*0.07; 
V(:,:,:,2) = V(:,:,:,2) + B*0.07; 
V(:,:,:,1) = V(:,:,:,1) + B*0.07; 
V(tracer1>0 & slc6a3_sub>0) = 65535;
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

% RGB volume: red = tracer (normalized signal x 255), green and blue = region mask, plus the outline of the brain mask
V = zeros([size(tracer), 3]);
V(:,:,:,2) = region_mask;
V(:,:,:,3) = region_mask;  
V(:,:,:,1) = tracer*255; 
B = bwperim(brain)*255;
V(:,:,:,3) = V(:,:,:,3) + B*0.05; 
V(:,:,:,2) = V(:,:,:,2) + B*0.05; 
V(:,:,:,1) = V(:,:,:,1) + B*0.05; 
% Voxels of the region mask with tracer signal are set to 65535 (first channel).
V(tracer>0 & region_mask>0) = 65535;

h = volshow(V);
viewer = h.Parent;
viewer.BackgroundColor="white";
viewer.BackgroundGradient="off";%% show region mask with tracer


%%  layer specific
% RGB volume: red = cplx3, green = nr4a2, blue = btbd3, plus the outline of the brain mask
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

% Opacity per voxel
Adata = zeros(size(reln));
Adata(btbd3) = 0.2
Adata(nr4a2) = 0.05
Adata(cplx3) = 0.3
% Opacity 0.7 where two volumes are both above 120
Adata(btbd3 > 120 & nr4a2 > 120) = 0.7;
Adata(btbd3 > 120 & cplx3 > 120) = 0.7;
Adata(apba1 > 120 & nr4a2 > 120) = 0.7;
h.AlphaData = Adata;

%%  COMBO 2 CHANNELS

% drd1 and tracer: red = tracer, blue = drd1, plus the outline of the brain mask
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
load_viewer_settings(viewer, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/medial_view.mat');
%save_viewer_settings(viewer,'/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/medial_view.mat');
frame = getframe(viewer.Parent);
imwrite(frame.cdata, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/drd1_tracer_medial.png');

% macro view, ventral
load_viewer_settings(viewer,'/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/drd1_tracer_ventral_macro_view.mat');
%save_viewer_settings(viewer,'/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/ventral_macro_view.mat');
frame = getframe(viewer.Parent);
imwrite(frame.cdata, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/drd1_tracer_ventral_macro.png');

%% slc6a3 and tracer; slc6a3 and drd1

% slc6a3 and tracer: red = tracer, green = slc6a3, plus the outline of the brain mask
V = zeros([size(tracer1), 3]);
V(:,:,:,2) = slc6a3_sub; 
V(:,:,:,1) = tracer1; 
B = bwperim(brain)*255;
V(:,:,:,2) = V(:,:,:,2) + B*0.05; 
V(:,:,:,1) = V(:,:,:,1) + B*0.05; 
V(tracer1>0 & slc6a3_sub>0) = 65535;

h = volshow(V);
viewer = h.Parent;
viewer.BackgroundColor="white";
viewer.BackgroundGradient="off";

% anterior view
load_viewer_settings(viewer, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/anterior_view.mat');
frame = getframe(viewer.Parent);
imwrite(frame.cdata, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/slc6a3_tracer_anterior.png');

% ventral view
load_viewer_settings(viewer, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/ventral_view.mat');
frame = getframe(viewer.Parent);
imwrite(frame.cdata, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/slc6a3_tracer_ventral.png');

% medial view
load_viewer_settings(viewer, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/medial_view.mat');
frame = getframe(viewer.Parent);
imwrite(frame.cdata, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/slc6a3_tracer_medial.png');

% macro view, ventral
load_viewer_settings(viewer,'/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/slc6a3_tracer_ventral_macro_view.mat');
%save_viewer_settings(viewer,'/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/slc6a3_tracer_ventral_macro_view.mat');
frame = getframe(viewer.Parent);
imwrite(frame.cdata, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/slc6a3_tracer_ventral_macro.png');


% slc6a3 and drd1: green = slc6a3, blue = drd1, plus the outline of the brain mask
V = zeros([size(tracer1), 3]);
V(:,:,:,2) = slc6a3_sub; 
V(:,:,:,3) = drd1_sub; 
B = bwperim(brain)*255;
V(:,:,:,2) = V(:,:,:,2) + B*0.05; 
V(:,:,:,3) = V(:,:,:,3) + B*0.05; 
% Voxels positive in both genes are set to 255 (first channel).
V(drd1_sub>0 & slc6a3_sub>0) = 255;

h = volshow(V);
viewer = h.Parent;
viewer.BackgroundColor="white";
viewer.BackgroundGradient="off";

% anterior view
load_viewer_settings(viewer, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/anterior_view.mat');
frame = getframe(viewer.Parent);
imwrite(frame.cdata, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/slc6a3_drd1_anterior.png');

% ventral view
load_viewer_settings(viewer, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/ventral_view.mat');
frame = getframe(viewer.Parent);
imwrite(frame.cdata, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/slc6a3_drd1_ventral.png');

% medial view
load_viewer_settings(viewer, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/medial_view.mat');
frame = getframe(viewer.Parent);
imwrite(frame.cdata, '/home/username/shimogori/shimogori_adult/postprocessing/vis/TRACER/slc6a3_drd1_medial.png');
