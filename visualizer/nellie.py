import napari, tifffile
movie = tifffile.imread("data/nellie/yeast_3d_mitochondria.ome.tif")   # (30, 17, 192, 279)
v = napari.Viewer(ndisplay=3)
v.add_image(movie, scale=(1, 0.25, 0.0655, 0.0655), rendering="mip", colormap="magma")
napari.run()