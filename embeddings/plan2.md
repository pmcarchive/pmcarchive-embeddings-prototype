# to do

The basics of embeddings search have been implemented (see embeddings/README.md).
We now need to better optimize this for users. 

- the metadata now contains full URLs to the image locations, rather than all examples being in local folder. Ensure the Rake processing tasks can fetch the images for processing. Items now also include compound objects where one record might have several related image versions.
- the folder "objects/test/" contains some example images a user might upload to attempt reverse image searching. The file "objects/test/test_chops.csv" contains a key that matches the test image file with the "objectid" value of the correct matching item in the project metadata "_data/cb-pmcarchive.csv". Some of the test images introduce realistic challenges of the printer mark in context on the paper with other distractions or other marks. Let's use this test set to help evaluate approaches with different models.
- Finish implementing UI for embeddings search. Providing enough context and tips, while simplifying use.
