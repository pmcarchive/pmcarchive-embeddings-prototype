# to do

The basics of embeddings search have been implemented (see embeddings/README.md).
We now need to better optimize this for users. 
The aim is to provide a useful alternative search for the Print Marks collection, including a "reverse image search" approach. 
The challenge is that users could upload a wide variety of images to reverse search

## Project metadata changes

- the metadata now contains full URLs to the image locations, rather than all examples being in local folder. Ensure the Rake processing tasks include ability to fetch the images for processing. 
- Items now also include compound objects where one record might have several related image versions. These might be vector, processed, or raw versions of the mark in different contexts. The search would still match at image level, but needs to be aware of the parent item to link to the correct record.

## Test objects

- the folder "objects/test/" contains some example images a user might upload to attempt reverse image searching. 
- The file "objects/test/test_chops.csv" contains a key that matches the test image file with the "objectid" value of the correct matching item in the project metadata "_data/cb-pmcarchive.csv". 
- Some of the test images introduce realistic challenges of the printer mark in context on the paper with other distractions or other marks. 

Let's use this test set to help evaluate approaches with different models and preprocessing possibilities.
Let's create tips and tricks to help users understand the best ways to search, and document limitations of the different models and settings.

## User interface

The updated search function will live on its own page. 
Finish implementing UI for embeddings search, providing enough context and tips, while simplifying use.

