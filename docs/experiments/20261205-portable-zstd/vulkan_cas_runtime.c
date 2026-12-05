// Research runtime for testing the same clspv kernels with native Vulkan.
// Single owner, one fence per batch; not the production Rust scheduler.
#define _GNU_SOURCE
#include <vulkan/vulkan.h>
#include <linux/udmabuf.h>
#include <linux/dma-buf.h>
#include <sys/mman.h>
#include <sys/ioctl.h>
#include <fcntl.h>
#include <unistd.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>

#define VK(x) do { VkResult r=(x); if(r!=VK_SUCCESS){fprintf(stderr,"%s: %d\n",#x,r);exit(1);} } while(0)
#define NEED(x) do { if(!(x)){fprintf(stderr,"%s failed: %s\n",#x,strerror(errno));exit(2);} } while(0)
enum { MAX_DISPATCH=128, MAX_BUFFERS=128, MAX_ARGS=32 };
typedef struct Allocation {
    VkBuffer buffer;
    VkDeviceMemory memory;
    void *host;
    size_t size,allocation_size;
    int fd,dma,active;
} Allocation;
typedef struct { Allocation *root;size_t offset,size; } Region;
typedef struct {
    VkShaderModule module;
    VkDescriptorSetLayout descriptors;
    VkPipelineLayout layout;
    VkPipeline pipeline;
    unsigned count,bindings[MAX_ARGS],push_size,local;
} Kernel;
static VkInstance instance;
static VkPhysicalDevice physical;
static VkPhysicalDeviceMemoryProperties memories;
static VkPhysicalDeviceProperties properties;
static VkDevice device;
static VkQueue queue;
static uint32_t family;
static VkCommandPool command_pool;
static VkCommandBuffer command;
static VkFence fence;
static VkQueryPool queries;
static VkDescriptorPool descriptor_pool;
static PFN_vkGetMemoryFdPropertiesKHR fd_properties;
static Allocation *roots[MAX_BUFFERS];
static unsigned num_roots,recorded,timestamp_bits;
static int recording;
static double timings[MAX_DISPATCH];

void rt_open(void) {
    NEED(!device);
    VkApplicationInfo app={.sType=VK_STRUCTURE_TYPE_APPLICATION_INFO,.apiVersion=VK_API_VERSION_1_2};
    VkInstanceCreateInfo ii={.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,.pApplicationInfo=&app};
    VK(vkCreateInstance(&ii,NULL,&instance));
    uint32_t n=0;VK(vkEnumeratePhysicalDevices(instance,&n,NULL));NEED(n);
    VkPhysicalDevice *devices=calloc(n,sizeof *devices);NEED(devices);
    VK(vkEnumeratePhysicalDevices(instance,&n,devices));
    for(unsigned i=0;i<n;i++){
        vkGetPhysicalDeviceProperties(devices[i],&properties);
        if(properties.deviceType==VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU){physical=devices[i];break;}
    }
    free(devices);NEED(physical);
    fprintf(stderr,"Vulkan device: %s\n",properties.deviceName);
    vkGetPhysicalDeviceMemoryProperties(physical,&memories);
    vkGetPhysicalDeviceQueueFamilyProperties(physical,&n,NULL);
    VkQueueFamilyProperties *qs=calloc(n,sizeof *qs);NEED(qs);
    vkGetPhysicalDeviceQueueFamilyProperties(physical,&n,qs);
    for(family=0;family<n;family++)if(qs[family].queueFlags&VK_QUEUE_COMPUTE_BIT)break;
    NEED(family<n);timestamp_bits=qs[family].timestampValidBits;free(qs);
    NEED(timestamp_bits);
    float priority=1.0;
    VkDeviceQueueCreateInfo qi={.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,.queueFamilyIndex=family,.queueCount=1,.pQueuePriorities=&priority};
    VkPhysicalDeviceVulkan12Features v12={.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,.shaderInt8=VK_TRUE,.storageBuffer8BitAccess=VK_TRUE};
    VkPhysicalDeviceVulkan11Features v11={.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,.pNext=&v12,.storageBuffer16BitAccess=VK_TRUE,.variablePointersStorageBuffer=VK_TRUE,.variablePointers=VK_TRUE};
    VkPhysicalDeviceFeatures enabled={.shaderInt64=VK_TRUE,.shaderInt16=VK_TRUE};
    const char *extensions[]={VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME};
    VkDeviceCreateInfo di={.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,.pNext=&v11,.pEnabledFeatures=&enabled,.queueCreateInfoCount=1,.pQueueCreateInfos=&qi,.enabledExtensionCount=2,.ppEnabledExtensionNames=extensions};
    VK(vkCreateDevice(physical,&di,NULL,&device));
    vkGetDeviceQueue(device,family,0,&queue);
    fd_properties=(PFN_vkGetMemoryFdPropertiesKHR)vkGetDeviceProcAddr(device,"vkGetMemoryFdPropertiesKHR");NEED(fd_properties);
    VkCommandPoolCreateInfo cpi={.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,.queueFamilyIndex=family};
    VK(vkCreateCommandPool(device,&cpi,NULL,&command_pool));
    VkCommandBufferAllocateInfo cai={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,.commandPool=command_pool,.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY,.commandBufferCount=1};
    VK(vkAllocateCommandBuffers(device,&cai,&command));
    VkFenceCreateInfo fi={.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};VK(vkCreateFence(device,&fi,NULL,&fence));
    VkQueryPoolCreateInfo qpi={.sType=VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,.queryType=VK_QUERY_TYPE_TIMESTAMP,.queryCount=MAX_DISPATCH*2};
    VK(vkCreateQueryPool(device,&qpi,NULL,&queries));
    VkDescriptorPoolSize ps={.type=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.descriptorCount=MAX_ARGS*MAX_DISPATCH};
    VkDescriptorPoolCreateInfo dpi={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,.maxSets=MAX_DISPATCH,.poolSizeCount=1,.pPoolSizes=&ps};
    VK(vkCreateDescriptorPool(device,&dpi,NULL,&descriptor_pool));
}
size_t rt_alignment(void){return properties.limits.minStorageBufferOffsetAlignment;}
static uint32_t memory_type(uint32_t mask,int host,int dma) {
    uint32_t best=UINT32_MAX;int score=-1;
    for(uint32_t i=0;i<memories.memoryTypeCount;i++){
        if(!(mask&(1u<<i)))continue;
        VkMemoryPropertyFlags f=memories.memoryTypes[i].propertyFlags;
        if(host&&(f&(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))!=(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))continue;
        if(!host&&!(f&VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))continue;
        int s=host?(!!(f&VK_MEMORY_PROPERTY_HOST_CACHED_BIT)*4+!!(f&VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)):(!(f&VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)*4);
        if(dma&&f&VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)s=0;
        if(s>score){score=s;best=i;}
    }
    NEED(best!=UINT32_MAX);return best;
}
void *rt_buffer(size_t size,int host,int dma) {
    NEED(size&&num_roots<MAX_BUFFERS&&!recording);
    Allocation *a=calloc(1,sizeof *a);NEED(a);a->fd=a->dma=-1;a->size=(size+3)&~(size_t)3;
    VkExternalMemoryBufferCreateInfo ext={.sType=VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,.handleTypes=VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT};
    VkBufferCreateInfo bi={.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,.pNext=dma?&ext:NULL,.size=a->size,.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT,.sharingMode=VK_SHARING_MODE_EXCLUSIVE};
    VK(vkCreateBuffer(device,&bi,NULL,&a->buffer));
    VkMemoryRequirements req;vkGetBufferMemoryRequirements(device,a->buffer,&req);
    VkImportMemoryFdInfoKHR imp={.sType=VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,.handleType=VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT};
    VkMemoryDedicatedAllocateInfo dedicated={.sType=VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,.buffer=a->buffer};
    VkMemoryAllocateInfo ai={.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,.allocationSize=req.size};
    uint32_t mask=req.memoryTypeBits;
    if(dma){
        VkPhysicalDeviceExternalBufferInfo ei={.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO,.usage=bi.usage,.handleType=ext.handleTypes};
        VkExternalBufferProperties ep={.sType=VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
        vkGetPhysicalDeviceExternalBufferProperties(physical,&ei,&ep);
        NEED(ep.externalMemoryProperties.externalMemoryFeatures&VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT);
        if(ep.externalMemoryProperties.externalMemoryFeatures&VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT)imp.pNext=&dedicated;
        size_t page=sysconf(_SC_PAGESIZE);ai.allocationSize=(req.size+page-1)/page*page;
        a->fd=memfd_create("vk-cas",MFD_CLOEXEC|MFD_ALLOW_SEALING);NEED(a->fd>=0);
        NEED(!ftruncate(a->fd,ai.allocationSize));NEED(!fcntl(a->fd,F_ADD_SEALS,F_SEAL_SHRINK|F_SEAL_GROW));
        int control=open("/dev/udmabuf",O_RDWR|O_CLOEXEC);NEED(control>=0);
        struct udmabuf_create args={.memfd=a->fd,.flags=UDMABUF_FLAGS_CLOEXEC,.size=ai.allocationSize};
        a->dma=ioctl(control,UDMABUF_CREATE,&args);NEED(a->dma>=0);close(control);
        VkMemoryFdPropertiesKHR fp={.sType=VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
        VK(fd_properties(device,imp.handleType,a->dma,&fp));mask&=fp.memoryTypeBits;
        imp.fd=fcntl(a->dma,F_DUPFD_CLOEXEC,0);NEED(imp.fd>=0);ai.pNext=&imp;
        a->host=mmap(NULL,ai.allocationSize,PROT_READ|PROT_WRITE,MAP_SHARED,a->fd,0);NEED(a->host!=MAP_FAILED);
    }
    ai.memoryTypeIndex=memory_type(mask,host||dma,dma);
    a->allocation_size=ai.allocationSize;
    VK(vkAllocateMemory(device,&ai,NULL,&a->memory));VK(vkBindBufferMemory(device,a->buffer,a->memory,0));
    if(host&&!dma)VK(vkMapMemory(device,a->memory,0,VK_WHOLE_SIZE,0,&a->host));
    roots[num_roots++]=a;
    Region *r=malloc(sizeof *r);NEED(r);*r=(Region){a,0,a->size};return r;
}
void *rt_subbuffer(Region *parent,size_t offset,size_t size){
    NEED(size&&offset<=parent->size&&size<=parent->size-offset&&!(offset%rt_alignment()));
    NEED(((size+3)&~(size_t)3)<=parent->size-offset);
    Region *r=malloc(sizeof *r);NEED(r);*r=(Region){parent->root,parent->offset+offset,(size+3)&~(size_t)3};return r;
}
static void dma_sync(Allocation *a,uint64_t flags){
    if(a->dma<0)return;
    struct dma_buf_sync sync={.flags=flags};
    int rc;do {rc=ioctl(a->dma,DMA_BUF_IOCTL_SYNC,&sync);}while(rc<0&&(errno==EINTR||errno==EAGAIN));
    NEED(!rc);
}
static void ownership(int acquire){
    VkBufferMemoryBarrier barriers[MAX_BUFFERS];unsigned n=0;
    for(unsigned i=0;i<num_roots;i++){
        Allocation *a=roots[i];if(a->dma<0)continue;
        NEED(!a->active);
        barriers[n++]=(VkBufferMemoryBarrier){.sType=VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
          .srcAccessMask=acquire?0:VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT,
          .dstAccessMask=acquire?VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT:0,
          .srcQueueFamilyIndex=acquire?VK_QUEUE_FAMILY_EXTERNAL:family,.dstQueueFamilyIndex=acquire?family:VK_QUEUE_FAMILY_EXTERNAL,
          .buffer=a->buffer,.size=VK_WHOLE_SIZE};
    }
    if(n)vkCmdPipelineBarrier(command,acquire?VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT:VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,acquire?VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT:VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,0,0,NULL,n,barriers,0,NULL);
}
static void start(void){
    if(recording)return;
    recorded=0;VK(vkResetCommandPool(device,command_pool,0));VK(vkResetDescriptorPool(device,descriptor_pool,0));
    VkCommandBufferBeginInfo begin={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};VK(vkBeginCommandBuffer(command,&begin));
    vkCmdResetQueryPool(command,queries,0,MAX_DISPATCH*2);
    VkMemoryBarrier before={.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER,.srcAccessMask=VK_ACCESS_HOST_WRITE_BIT,.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT};
    vkCmdPipelineBarrier(command,VK_PIPELINE_STAGE_HOST_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&before,0,NULL,0,NULL);
    ownership(1);recording=1;
}
unsigned rt_finish(double *out){
    if(!recording)return 0;
    VkMemoryBarrier after={.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER,.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT,.dstAccessMask=VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(command,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&after,0,NULL,0,NULL);
    ownership(0);VK(vkEndCommandBuffer(command));
    VK(vkResetFences(device,1,&fence));
    VkSubmitInfo sub={.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO,.commandBufferCount=1,.pCommandBuffers=&command};
    VK(vkQueueSubmit(queue,1,&sub,fence));VK(vkWaitForFences(device,1,&fence,VK_TRUE,UINT64_MAX));
    uint64_t ticks[MAX_DISPATCH*2];
    VK(vkGetQueryPoolResults(device,queries,0,recorded*2,recorded*2*sizeof(uint64_t),ticks,sizeof(uint64_t),VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT));
    uint64_t mask=timestamp_bits==64?UINT64_MAX:(1ull<<timestamp_bits)-1;
    for(unsigned i=0;i<recorded;i++)timings[i]=((ticks[i*2+1]-ticks[i*2])&mask)*properties.limits.timestampPeriod/1e6;
    if(out)memcpy(out,timings,recorded*sizeof(double));
    recording=0;return recorded;
}
void *rt_map(Region *r,int write){
    Allocation *a=r->root;NEED(!recording&&a->host&&!a->active);
    dma_sync(a,DMA_BUF_SYNC_START|(write?DMA_BUF_SYNC_WRITE:DMA_BUF_SYNC_READ));a->active=write?2:1;
    return (char*)a->host+r->offset;
}
void rt_unmap(Region *r){
    Allocation *a=r->root;NEED(a->active);
    dma_sync(a,DMA_BUF_SYNC_END|(a->active==2?DMA_BUF_SYNC_WRITE:DMA_BUF_SYNC_READ));a->active=0;
}
int rt_fd(Region *r){return r->root->fd;}
void *rt_kernel(const uint32_t *code,size_t bytes,const char *name,unsigned local,unsigned count,const unsigned *bindings,unsigned push_size){
    NEED(local&&local<=properties.limits.maxComputeWorkGroupSize[0]&&local<=properties.limits.maxComputeWorkGroupInvocations);
    NEED(count<=MAX_ARGS&&push_size<=properties.limits.maxPushConstantsSize);
    Kernel *k=calloc(1,sizeof *k);NEED(k);k->count=count;k->local=local;k->push_size=push_size;
    memcpy(k->bindings,bindings,count*sizeof(unsigned));
    VkShaderModuleCreateInfo si={.sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,.codeSize=bytes,.pCode=code};VK(vkCreateShaderModule(device,&si,NULL,&k->module));
    VkDescriptorSetLayoutBinding bs[MAX_ARGS];
    for(unsigned i=0;i<count;i++)bs[i]=(VkDescriptorSetLayoutBinding){.binding=bindings[i],.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.descriptorCount=1,.stageFlags=VK_SHADER_STAGE_COMPUTE_BIT};
    VkDescriptorSetLayoutCreateInfo li={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,.bindingCount=count,.pBindings=bs};
    VK(vkCreateDescriptorSetLayout(device,&li,NULL,&k->descriptors));
    VkPushConstantRange pr={.stageFlags=VK_SHADER_STAGE_COMPUTE_BIT,.size=push_size};
    VkPipelineLayoutCreateInfo pi={.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,.setLayoutCount=1,.pSetLayouts=&k->descriptors,.pushConstantRangeCount=!!push_size,.pPushConstantRanges=&pr};
    VK(vkCreatePipelineLayout(device,&pi,NULL,&k->layout));
    uint32_t sizes[3]={local,1,1};
    VkSpecializationMapEntry entries[3]={{0,0,4},{1,4,4},{2,8,4}};
    VkSpecializationInfo spec={.mapEntryCount=3,.pMapEntries=entries,.dataSize=sizeof sizes,.pData=sizes};
    VkComputePipelineCreateInfo ci={.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,.stage={.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,.stage=VK_SHADER_STAGE_COMPUTE_BIT,.module=k->module,.pName=name,.pSpecializationInfo=&spec},.layout=k->layout};
    VK(vkCreateComputePipelines(device,VK_NULL_HANDLE,1,&ci,NULL,&k->pipeline));
    return k;
}
void rt_run(Kernel *k,unsigned groups,Region **args,const void *push){
    NEED(groups&&groups<=properties.limits.maxComputeWorkGroupCount[0]&&recorded<MAX_DISPATCH);
    start();
    VkDescriptorSetAllocateInfo ai={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,.descriptorPool=descriptor_pool,.descriptorSetCount=1,.pSetLayouts=&k->descriptors};
    VkDescriptorSet set;VK(vkAllocateDescriptorSets(device,&ai,&set));
    VkDescriptorBufferInfo infos[MAX_ARGS];VkWriteDescriptorSet writes[MAX_ARGS];
    for(unsigned i=0;i<k->count;i++){
        Region *r=args[i];NEED(r&&!r->root->active&&r->size<=properties.limits.maxStorageBufferRange);
        infos[i]=(VkDescriptorBufferInfo){.buffer=r->root->buffer,.offset=r->offset,.range=r->size};
        writes[i]=(VkWriteDescriptorSet){.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,.dstSet=set,.dstBinding=k->bindings[i],.descriptorCount=1,.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.pBufferInfo=&infos[i]};
    }
    vkUpdateDescriptorSets(device,k->count,writes,0,NULL);
    vkCmdBindPipeline(command,VK_PIPELINE_BIND_POINT_COMPUTE,k->pipeline);
    vkCmdBindDescriptorSets(command,VK_PIPELINE_BIND_POINT_COMPUTE,k->layout,0,1,&set,0,NULL);
    if(k->push_size)vkCmdPushConstants(command,k->layout,VK_SHADER_STAGE_COMPUTE_BIT,0,k->push_size,push);
    vkCmdWriteTimestamp(command,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,queries,recorded*2);
    vkCmdDispatch(command,groups,1,1);
    vkCmdWriteTimestamp(command,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,queries,recorded*2+1);recorded++;
    VkMemoryBarrier dep={.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER,.srcAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT,.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT};
    vkCmdPipelineBarrier(command,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&dep,0,NULL,0,NULL);
}
void rt_free_kernel(Kernel *k){NEED(!recording);vkDestroyPipeline(device,k->pipeline,NULL);vkDestroyPipelineLayout(device,k->layout,NULL);vkDestroyDescriptorSetLayout(device,k->descriptors,NULL);vkDestroyShaderModule(device,k->module,NULL);free(k);}
void rt_free_region(Region *r){free(r);}
void rt_close(void){
    NEED(!recording);
    for(unsigned i=0;i<num_roots;i++){
        Allocation *a=roots[i];NEED(!a->active);
        vkDestroyBuffer(device,a->buffer,NULL);
        if(a->host&&a->dma<0)vkUnmapMemory(device,a->memory);
        vkFreeMemory(device,a->memory,NULL);
        if(a->dma>=0){munmap(a->host,a->allocation_size);close(a->dma);close(a->fd);}
        free(a);
    }
    vkDestroyDescriptorPool(device,descriptor_pool,NULL);vkDestroyQueryPool(device,queries,NULL);vkDestroyFence(device,fence,NULL);vkDestroyCommandPool(device,command_pool,NULL);vkDestroyDevice(device,NULL);vkDestroyInstance(instance,NULL);
    device=VK_NULL_HANDLE;physical=VK_NULL_HANDLE;num_roots=recorded=0;
}
